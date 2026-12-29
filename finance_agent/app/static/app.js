const historyEl = document.getElementById("history");
const formEl = document.getElementById("composer");
const messageEl = document.getElementById("message");
const statusEl = document.getElementById("status");
const newChatEl = document.getElementById("new-chat");

function currentUserId() {
  let userId = localStorage.getItem("user_id");
  if (!userId) {
    userId = crypto.randomUUID();
    localStorage.setItem("user_id", userId);
  }
  return userId;
}

function currentThreadId() {
  let threadId = localStorage.getItem("thread_id");
  if (!threadId) {
    threadId = crypto.randomUUID();
    localStorage.setItem("thread_id", threadId);
  }
  return threadId;
}

function setStatus(text) {
  statusEl.textContent = text;
}

function appendBubble(role, text, sources) {
  const bubble = document.createElement("article");
  bubble.className = `bubble ${role}`;
  bubble.textContent = text;
  if (sources && sources.length) {
    const block = document.createElement("div");
    block.className = "sources";
    const title = document.createElement("strong");
    title.textContent = "Источники";
    block.appendChild(title);
    const list = document.createElement("ul");
    sources.forEach((source) => {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noreferrer";
      link.textContent = `${source.title} (${source.period}), стр. ${source.page}`;
      item.appendChild(link);
      list.appendChild(item);
    });
    block.appendChild(list);
    bubble.appendChild(block);
  }
  historyEl.appendChild(bubble);
  historyEl.scrollTop = historyEl.scrollHeight;
}

newChatEl.addEventListener("click", () => {
  localStorage.setItem("thread_id", crypto.randomUUID());
  historyEl.innerHTML = "";
  setStatus("Начат новый независимый диалог.");
});

let sending = false;

messageEl.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) {
    return;
  }
  event.preventDefault();
  formEl.requestSubmit();
});

formEl.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = messageEl.value.trim();
  if (!message || sending) {
    return;
  }
  sending = true;
  appendBubble("user", message);
  messageEl.value = "";
  setStatus("Ждём ответ ассистента...");
  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-User-Id": currentUserId(),
      },
      body: JSON.stringify({
        message,
        thread_id: currentThreadId(),
        user_id: currentUserId(),
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Запрос не выполнен");
    }
    appendBubble("assistant", payload.answer, payload.sources || []);
    if (payload.status === "error") {
      setStatus(payload.error || "Ассистент вернул ошибку.");
    } else {
      setStatus("");
    }
  } catch (error) {
    appendBubble("assistant", "Запрос не выполнен. Попробуйте ещё раз.");
    setStatus(error.message);
  } finally {
    sending = false;
  }
});
