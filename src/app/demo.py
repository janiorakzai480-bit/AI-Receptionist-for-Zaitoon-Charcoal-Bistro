"""
Gradio chat demo for Zaitoon & Charcoal Bistro AI Receptionist.
"""

import sys
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import gradio as gr
from src.app.receptionist import Receptionist
from src.tools.bookings import list_bookings, init_db

init_db()
bot = Receptionist(use_baseline=True)  # Start with baseline; swap to fine-tuned later


def respond(message, chat_history):
    if not message or not message.strip():
        return chat_history, ""
    result = bot.chat(message.strip())
    reply = result["reply"]
    if result["handoff"]:
        reply = f"⚠️ HANDOFF: {reply}"
    if result.get("tool_result") and result["tool_result"].get("booking_id"):
        reply += f"\n\n📋 Booking ID: {result['tool_result']['booking_id']}"
    chat_history = list(chat_history or [])
    chat_history.extend([
        {"role": "user", "content": message.strip()},
        {"role": "assistant", "content": reply}
    ])
    return chat_history, ""


def reset():
    bot.reset()
    return [], ""


def show_bookings():
    rows = list_bookings(15)
    if not rows:
        return "No bookings yet."
    lines = ["| ID | Guest | Party | Date | Time | Status |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['guest_label']} | {r['party_size']} | {r['date']} | {r['time_slot']} | {r['status']} |")
    return "\n".join(lines)


with gr.Blocks(title="Zaitoon & Charcoal Bistro – AI Receptionist") as demo:
    gr.Markdown(
        """
        # 🌶️ Zaitoon & Charcoal Bistro – AI Receptionist
        Rule-based baseline AI assistant for bookings, menu & allergen questions.
        
        **Safety**: Allergen answers come only from the knowledge file. Unsure or out-of-scope requests are handed off to a human.
        """
    )
    chatbot = gr.Chatbot(height=420, label="Conversation")
    with gr.Row():
        msg = gr.Textbox(
            placeholder="e.g. Book a table for 4 on 2026-12-15 at 19:00 under Alex Rivera",
            label="Your message",
            scale=4,
        )
        send = gr.Button("Send", variant="primary", scale=1)
    with gr.Row():
        clear = gr.Button("Clear conversation")
        refresh_bookings = gr.Button("Show recent bookings")
    bookings_md = gr.Markdown("### Recent bookings\n*(click button to refresh)*")

    send.click(respond, [msg, chatbot], [chatbot, msg])
    msg.submit(respond, [msg, chatbot], [chatbot, msg])
    clear.click(reset, None, [chatbot, msg])
    refresh_bookings.click(show_bookings, None, bookings_md)

    gr.Examples(
        examples=[
            "What are your opening hours?",
            "Tell me about the Butter Chicken. Does it contain nuts?",
            "Book a table for 3 on 2026-12-20 at 19:00 under Jordan Lee",
            "I'd like to cancel booking ABC12DEF",
            "Can you deliver to my house?",
            "I'm severely allergic to nuts – can you guarantee no cross-contamination?",
        ],
        inputs=msg,
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
