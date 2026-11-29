## LLM
## Tools - LangChain Agent
## Agent
## Memory
## Stream
## Web Interface - streamlit

from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver 
import streamlit as st
from langchain_agentsearch import AgentSearchTool

llm = "claude-sonnet-4-6"
search = AgentSearchTool(mode="free") # Search tool for the agent
tools = [search]
# memory = InMemorySaver() # Memory for the agent

# store memory in session state
if "memory" not in st.session_state:
    st.session_state.memory = InMemorySaver()
    # store messages in session state
    st.session_state.message = []

agent = create_agent(
    model=llm,
    tools=tools,
    checkpointer= st.session_state.memory,
    system_prompt="You are AgentSearch Agent, you can perform search queries and provide relevant information from the search results."
)

# Building Web Interface #
st.subheader("LangChain Agent with Search Tool")

query = st.chat_input("Enter your query here:")

if query:
    st.session_state.message.append({"role": "user", "content": query})
    # st.chat_message("user").markdown(query)
    response = agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        {"configurable": {"thread_id": "1"}},
        stream_mode="messages"
    )


    ai_container = st.chat_message("ai")
    with ai_container:
        message_placeholder = st.empty()
        message = ""
        for message_chunk, metadata in response:
            if metadata.get("langgraph_node") != "model":
                continue

            content = message_chunk.content
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = "".join(
                    block["text"]
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )
            else:
                text = ""

            if text:
                message += text
                message_placeholder.write(message)

        st.session_state.message.append({"role": "ai", "content": message})


    # answer = response["messages"][-1].content
    # st.session_state.message.append({"role": "ai", "content": answer})
    # # st.chat_message("bot").markdown(answer)

for message in st.session_state.message:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)