"""
managed_agent_run.py
────────────────────
Interactive Claude Managed Agent for invoice processing.
Watch the session live in the Anthropic Console!

Usage:
  python managed_agent_run.py

Then just type naturally:
  > Process the invoice acme_corp_invoice.pdf
  > What invoices are in the Box folder?
  > Show me all vendors in MongoDB
"""

import json
import os
import sys
import anthropic
from dotenv import load_dotenv
from box_extractor import extract_invoice, get_box_client
from mongo_client import find_vendor, save_invoice, insert_vendor, search_similar_vendors

load_dotenv(override=True)  # .env wins over stale shell exports

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

# Load agent config
with open("managed_agent_config.json") as f:
    config = json.load(f)


def run_tool(name: str, inputs: dict) -> str:
    """Execute a custom tool locally and return the result."""
    if name == "extract_invoice_from_box":
        return json.dumps(extract_invoice(inputs["file_id"]))
    if name == "search_similar_vendors":
        return json.dumps(search_similar_vendors(
            inputs["query"], inputs.get("limit", 5), min_score=0.78,
        ))
    if name == "find_vendor":
        return json.dumps(find_vendor(inputs["vendor_name"]))
    if name == "insert_vendor":
        return json.dumps({"vendor_id": insert_vendor(inputs)})
    if name == "save_invoice":
        return json.dumps({"invoice_id": save_invoice(inputs)})
    return json.dumps({"error": f"unknown tool: {name}"})


def list_box_files():
    """List files in the Box folder for context."""
    box_client = get_box_client()
    folder_id = os.environ.get("BOX_FOLDER_ID", "0")
    items = box_client.folders.get_folder_items(folder_id)
    files = []
    for item in items.entries:
        files.append({"name": item.name, "id": item.id, "type": item.type})
    return files


def process_stream(session_id: str):
    """
    Stream and handle events from the agent session.

    Custom tool flow (from Anthropic docs):
      1. Collect agent.tool_use events as they arrive
      2. When session.status_idle fires with stop_reason.type == "requires_action",
         execute the tools locally and send results back
      3. Resume streaming for the next round
    """
    while True:
        tool_events = {}  # event_id -> event (for custom tool calls)

        with client.beta.sessions.events.stream(session_id) as stream:
            for event in stream:
                if event.type == "agent.message":
                    for block in event.content:
                        if hasattr(block, "text"):
                            print(block.text, end="")
                    print()

                elif event.type == "agent.custom_tool_use":
                    print(f"\n  🔧 \033[33m{event.name}\033[0m")
                    if hasattr(event, "input") and event.input:
                        print(f"     {json.dumps(event.input)[:150]}")
                    tool_events[event.id] = event

                elif event.type == "session.status_idle":
                    stop = getattr(event, "stop_reason", None)
                    if stop and getattr(stop, "type", None) == "requires_action":
                        # Execute each pending custom tool
                        for event_id in stop.event_ids:
                            tool_event = tool_events[event_id]
                            result = run_tool(tool_event.name, tool_event.input)
                            print(f"     ✅ {tool_event.name} done ({len(result)} bytes)")

                            client.beta.sessions.events.send(
                                session_id,
                                events=[{
                                    "type": "user.custom_tool_result",
                                    "custom_tool_use_id": event_id,
                                    "content": [{"type": "text", "text": result}],
                                }],
                            )
                        break  # break inner loop to re-open stream for next round
                    else:
                        # end_turn or other — we're done
                        return


def main():
    # Show Box folder contents
    print("\033[36m╔══════════════════════════════════════════════════╗\033[0m")
    print("\033[36m║   📄 Box + MongoDB Invoice Agent (Claude)       ║\033[0m")
    print("\033[36m╚══════════════════════════════════════════════════╝\033[0m")
    print()

    box_files = list_box_files()
    if box_files:
        print("📂 Files in your Box folder:")
        for f in box_files:
            print(f"   • {f['name']}  (id: {f['id']})")
    else:
        print("📂 Box folder is empty — upload a file first.")
    print()

    # Create session
    session = client.beta.sessions.create(
        agent=config["agent_id"],
        environment_id=config["environment_id"],
        title="Interactive Invoice Processing",
    )
    print(f"🔗 \033[4mView live in Console:\033[0m")
    print(f"   https://platform.claude.com/workspaces/default/sessions/{session.id}")
    print()
    print("Type your message (or 'quit' to exit):")
    print("─" * 50)

    while True:
        try:
            user_input = input("\n\033[32m> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # Enrich with Box file context
        context = user_input
        if box_files and not any(f["id"] in user_input for f in box_files):
            file_list = ", ".join(f"{f['name']} (file_id: {f['id']})" for f in box_files)
            context = f"{user_input}\n\n[Context: Files in Box folder: {file_list}]"

        # Send message
        client.beta.sessions.events.send(
            session.id,
            events=[{
                "type": "user.message",
                "content": [{"type": "text", "text": context}],
            }],
        )

        print()
        process_stream(session.id)


if __name__ == "__main__":
    main()
