from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
)

def chat_node(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

graph = StateGraph(MessagesState)
graph.add_node("chat", chat_node)
graph.add_edge(START, "chat")
graph.add_edge("chat", END)
app = graph.compile()

def main():
    print("=== LangGraph Chatbot ===")
    print("Type 'exit' to quit.\n")

    messages = []

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            print("Bot: Goodbye!")
            break

        messages.append(HumanMessage(content=user_text))
        result = app.invoke({"messages": messages})
        messages = result["messages"]

        print(f"Bot: {messages[-1].content}\n")

if __name__ == "__main__":
    main()
