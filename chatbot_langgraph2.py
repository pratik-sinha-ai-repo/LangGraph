from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph.message import add_messages

load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task ="text-generation"
)
model = ChatHuggingFace(
    llm=llm,
)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    modelResponse = model.invoke(messages)
    return {'messages': messages + [modelResponse]}

checkpointer = MemorySaver()
graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)
chatbot = graph.compile(checkpointer=checkpointer)

def get_chatbot_response(user_message, thread_id='1'):
    config = {'configurable': {'thread_id': thread_id}}
    state = {'messages': [HumanMessage(content=user_message)]}
    response = chatbot.invoke(state, config=config)
    return response['messages'][-1].content
