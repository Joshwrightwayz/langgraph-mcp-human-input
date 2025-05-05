from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from datetime import timedelta
from typing import Dict
from utils import *
from fastapi import Depends, FastAPI, HTTPException, status, WebSocket, WebSocketDisconnect
from fastapi.security import OAuth2PasswordRequestForm
import os
from contextlib import asynccontextmanager
from contextlib import AsyncExitStack
import json
from typing_extensions import TypedDict, Literal, Annotated
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command, interrupt

ACCESS_TOKEN_EXPIRE_MINUTES = 30
DB_NAME = os.getenv("DB_NAME")
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

graph = None

# Configure LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-preview-04-17",
    google_api_key=GEMINI_API_KEY
)


class MCPClient:
    def __init__(self):
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()

    async def connect_to_server(self):
        server_params = StdioServerParameters(
            command="python",
            args=["food_ordering_mcp.py", DB_NAME],
            env=None,
        )

        stdio_transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
        self.stdio, self.write = stdio_transport
        self.session = await self.exit_stack.enter_async_context(ClientSession(self.stdio, self.write))

        await self.session.initialize()

    async def get_tools(self):
        tools = await load_mcp_tools(self.session)
        return tools

    async def cleanup(self):
        """Clean up resources"""
        await self.exit_stack.aclose()


mcp_client = MCPClient()


class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections[client_id] = websocket

    def disconnect(self, client_id: str):
        if client_id in self.active_connections:
            del self.active_connections[client_id]

    async def send_message(self, message: str, client_id: str):
        if client_id in self.active_connections:
            await self.active_connections[client_id].send_text(message)


manager = ConnectionManager()


class State(TypedDict):
    messages: Annotated[list, add_messages]


async def setup_graph(tools):
    llm_with_tools = llm.bind_tools(tools)

    async def call_llm(state):
        response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [response]}

    def route_after_llm(state) -> Literal[END, "run_tool"]:
        return END if not state["messages"][-1].tool_calls else "run_tool"

    async def run_tool_with_retry(state: State):
        """Run tools with retry"""
        MAX_RETRIES = 2
        last_error = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                tool_node = ToolNode(tools)
                result = await tool_node.ainvoke(state)
                has_error = any(getattr(msg, 'status', None) ==
                                'error' for msg in result.get('messages', []))
                if has_error:
                    last_error = result
                    continue
                else:
                    return result
            except Exception as e:
                last_error = {
                    "messages": [{str(e)}]}
        return last_error

    builder = StateGraph(State)
    builder.add_node(call_llm)
    builder.add_node('run_tool', run_tool_with_retry)

    builder.add_edge(START, "call_llm")
    builder.add_conditional_edges("call_llm", route_after_llm)
    builder.add_edge("run_tool", "call_llm")

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global graph
    try:
        await init_db()
        await mcp_client.connect_to_server()
        tools = await mcp_client.get_tools()
        graph = await setup_graph(tools)
        yield
    except Exception as error:
        await mcp_client.cleanup()

# Create the app with lifespan
app = FastAPI(lifespan=lifespan)


@app.post("/token")
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user = get_user(form_data.username)
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user["username"]}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


@app.websocket('/ws/chat')
async def websocket_chat(websocket: WebSocket):
    current_user = await get_current_websocket_user(websocket)

    if not current_user:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Not authenticated")
        return

    client_id = current_user.get('id')
    await manager.connect(websocket, client_id)

    system_instruction = f"""
        - **current_user_role**: "{current_user.get('role')}". The user's current role doesn't nnecessarily mean they don't have access to a restaurant as they might have been already granted access.
        - **user_id**: "{client_id}". This is the ID to be used for tool calls.
        - **role**: "child-can-view". This is the role to requet for if a users wants to create an access request.
        - **resource_instance** is required. Always specify this parameter as the ReBAC authorization model is been used in this system.
        - **reason**: Ask the user to provide a value for the reason parameter directly, without generating one yourself.
        NOTE: The only assignable role is **child-can-view**. Therefore, please do not prompt the user to specify a role—this role should be applied automatically when needed.

        ALWAYS begin by listing the available resource instances. These contain the list of restaurants users can order from, along with the corresponding IDs and keys needed for tool calls—since the `resource_instance` parameter is required for all tools.

        Starting with this list allows you to:
        - Show users the restaurants they can choose from before ordering a dish.
        - Ensure you have access to the correct IDs and keys for any subsequent tool calls.

        NOTE: ALWAYS begin by listing the available resource instances using the list_resource_instances tool.
    """

    try:
        config = {"configurable": {"thread_id": client_id}}

        while True:
            data = await websocket.receive_text()
            data = json.loads(data)

            message = data.get('message', '')
            type = data.get('type')

            invokeWith = {"messages": [
                SystemMessage(content=system_instruction),
                HumanMessage(content=message)
            ]}

            async for event in graph.astream(invokeWith, config, stream_mode='updates'):
                for key, value in event.items():
                    if key == 'call_llm' and value.get("messages"):
                        messages = value.get('messages', [])
                        content = messages[-1].content

                        if content:
                            response_text = ", ".join(content) if isinstance(
                                content, list) else str(content)
                            await manager.send_message(json.dumps({
                                "type": "text",
                                "content": response_text
                            }), client_id)

                        # Check for tool calls
                        has_tool_calls = any(
                            hasattr(msg, 'tool_calls') and isinstance(
                                msg.tool_calls, list) and len(msg.tool_calls) > 0
                            for msg in messages
                        )
                        if has_tool_calls:
                            await manager.send_message(json.dumps({
                                "type": "tool_call",
                                "content": 'Processing tool calls...'
                            }), client_id)
                        else:
                            await manager.send_message(json.dumps({
                                "type": "finished",
                            }), client_id)

                    elif key == '__interrupt__':
                        value = value[0].value
                        tool = value['tool_call']
                        print(
                            f"Interrupting with tool call: {tool['name']} with args {tool['args']}")
                        await manager.send_message(json.dumps({
                            "type": "interrupt",
                            "content": value['question'],
                            "tool": tool
                        }), client_id)
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as err:
        print(err)
        # Send error message to client
        await manager.send_message(json.dumps({
            "type": "error",
            "content": "An error occurred: " + str(err)
        }), client_id)
