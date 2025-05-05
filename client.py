import asyncio
import json
import httpx
import websockets
import sys

API_URL = "http://localhost:8000"  # Change if needed
WS_URL = "ws://localhost:8000"     # WebSocket URL


async def login(username: str, password: str) -> str | None:
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{API_URL}/token",
            data={
                "username": username,
                "password": password,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )

        if response.status_code == 200:
            token = response.json().get("access_token")
            print("✅ Login successful!\n")
            return token
        else:
            print(f"❌ Login failed: {response.json().get('detail')}")
            return None


async def chat(token: str):
    is_processing = False
    is_displayed_processing = False
    is_interrupt = False

    print("\n--- Chat session started ---")
    print("Type 'exit' to quit.\n")

    try:
        headers = {"Authorization": f"Bearer {token}"}

        async with websockets.connect(
            f"{WS_URL}/ws/chat",
            additional_headers=headers
        ) as websocket:
            async def receive_messages():
                nonlocal is_processing, is_displayed_processing, is_interrupt

                while True:
                    try:
                        message = await websocket.recv()
                        data = json.loads(message)

                        message_type = data.get("type")
                        content = data.get("content")
                        tool = data.get("tool")
                        match message_type:
                            case "text":
                                print(f"Assistant: {content}")
                            case "tool_call":
                                print(f"[Status] {content}")
                            case "interrupt":
                                tool_name = tool.get(
                                    'name') if tool else 'Unknown'
                                tool_args = tool.get('args') if tool else {}
                                print(
                                    f"Calling tool {tool_name} with args {tool_args}")
                                print(content)
                                is_interrupt = True
                                is_processing = False
                                is_displayed_processing = False
                            case "finished":
                                is_interrupt = False
                                is_processing = False
                                is_displayed_processing = False
                            case "error":
                                print(f"⚠️ Error: {content}")
                                is_interrupt = False
                                is_processing = False
                                is_displayed_processing = False
                    except Exception as e:
                        print(f"\n⚠️ Error receiving message: {str(e)}")
                        is_processing = False
                        is_displayed_processing = False
                        break

            # Start the receiver task
            receiver_task = asyncio.create_task(receive_messages())

            while True:
                if is_processing:
                    if not is_displayed_processing:
                        print("⏳ Processing previous message. Please wait...")
                        is_displayed_processing = True

                    await asyncio.sleep(1)
                    continue

                user_input = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: input("You: ")
                )

                if not user_input:
                    continue

                if user_input.lower() == "exit":
                    print("👋 Ending chat session.")
                    break

                # Set the processing flag before sending
                is_processing = True

                # Send the message
                payload = {
                    "message": user_input,
                    "type": 'interrupt' if is_interrupt else ''
                }

                try:
                    await websocket.send(json.dumps(payload))
                except Exception as e:
                    print(f"⚠️ Error sending message: {str(e)}")
                    is_processing = False
                    is_displayed_processing = False
                    break

            # WebSocket Clean up
            receiver_task.cancel()
    except websockets.exceptions.WebSocketException as e:
        print(f"⚠️ WebSocket connection error: {str(e)}")
    except Exception as e:
        print(f"⚠️ Unexpected error: {str(e)}")


async def main():
    print("👋 Welcome Food Ordering CLI tool!")

    username = input("Username: ").strip()
    password = input("Password: ").strip()

    token = await login(username, password)

    if token:
        await chat(token)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Program terminated by user.")
    except Exception as e:
        print(f"⚠️ Unexpected error: {str(e)}")
        sys.exit(1)
