import React, { useState, useRef, useEffect } from "react";
import "./chat.css";

// API call
async function sendMessage(message, session_id) {
  const res = await fetch("http://localhost:8000/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id }),
  });
  return res.json();
}

export default function ChatBox() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [typing, setTyping] = useState(false);
  const chatEndRef = useRef(null);

  // Session ID stored in localStorage
  const sessionId = useRef(
    localStorage.getItem("chat_session_id") || crypto.randomUUID()
  );

  useEffect(() => {
    localStorage.setItem("chat_session_id", sessionId.current);
  }, []);

  const scrollToBottom = () => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, typing]);

  const handleSend = async () => {
    if (!input.trim()) return;

    const userMsg = { role: "user", text: input };
    setMessages([...messages, userMsg]);
    setInput("");
    setTyping(true);

    try {
      const res = await sendMessage(input, sessionId.current);
      setTimeout(() => {
        setMessages((prev) => [...prev, { role: "bot", text: res.response }]);
        setTyping(false);
      }, 800);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "bot", text: "Oops! Something went wrong." },
      ]);
      setTyping(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === "Enter") {
      handleSend();
    }
  };

  return (
    <div className="chat-container">
      <div className="chat-header">LandSale Co - AI Assistant</div>

      <div className="chat-box">
        {messages.map((m, i) => (
          <div
            key={i}
            className={`chat-message ${m.role === "user" ? "user" : "bot"} animate-message`}
          >
            {m.text}
          </div>
        ))}
        {typing && (
          <div className="chat-message bot animate-message typing">
            <span></span>
            <span></span>
            <span></span>
          </div>
        )}
        <div ref={chatEndRef} />
      </div>

      <div className="input-area">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyPress={handleKeyPress}
          placeholder="Ask me about land, prices, loans..."
        />
        <button onClick={handleSend}>Send</button>
      </div>
    </div>
  );
}
