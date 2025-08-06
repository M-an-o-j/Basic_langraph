from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage
import os

# === 1. LLM Setup ===
llm = ChatOpenAI(
    model="gpt-3.5-turbo", 
    temperature=0,
    base_url="https://api.openai.com/v1",
    openai_api_key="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"
)

# === 2. State definition ===
class State(dict):
    """Dictionary-based state to carry input/output."""
    pass

# === 3. Classify input into question/summarize/elaborate ===
def classify_input(state: State) -> State:
    print(state, "state ====>")
    input_text = state["input"]

    messages = [
        SystemMessage(content="You are a command classifier. Respond with one word: "
                              "'question', 'summarize', or 'elaborate'. No other words."),
        HumanMessage(content=input_text)
    ]

    result = llm(messages).content.strip().lower()

    if "summarize" in result:
        classification = "summarize"
    elif "elaborate" in result:
        classification = "elaborate"
    elif "question" in result:
        classification = "question"
    else:
        classification = "question"  # fallback

    return State({
        **state,
        "next": classification
    })



# === 4. Answer question ===
def answer_question(state: State) -> State:
    input_text = state["input"]
    messages = [HumanMessage(content=f"Answer this question: {input_text}")]
    response = llm(messages).content.strip()
    return State({**state, "output": response})


def summarize_text(state: State) -> State:
    input_text = state["input"]
    messages = [HumanMessage(content=f"Summarize this: {input_text}")]
    response = llm(messages).content.strip()
    return State({**state, "output": response})


def elaborate_text(state: State) -> State:
    input_text = state["input"]
    messages = [HumanMessage(content=f"Elaborate on this: {input_text}")]
    response = llm(messages).content.strip()
    return State({**state, "output": response})


# === 7. Build the LangGraph ===
builder = StateGraph(State)

builder.add_node("classify_input", classify_input)
builder.add_node("answer_question", answer_question)
builder.add_node("summarize", summarize_text)
builder.add_node("elaborate", elaborate_text)

builder.set_entry_point("classify_input")

# Routing logic based on classification
builder.add_conditional_edges(
    "classify_input",
    lambda state: state["next"],
    {
        "question": "answer_question",
        "summarize": "summarize",
        "elaborate": "elaborate"
    }
)



# End edges
builder.add_edge("answer_question", END)
builder.add_edge("summarize", END)
builder.add_edge("elaborate", END)

graph = builder.compile()

# === 8. Run the graph ===
if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        result = graph.invoke({"input": user_input})
        print("Bot:", result["output"])

