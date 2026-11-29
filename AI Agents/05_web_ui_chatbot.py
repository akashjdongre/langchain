## LLM
## Tools - LangChain Agent
## Agent
## Memory
## Stream
## Web Interface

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
if "message" not in st.session_state:
    st.session_state.message = []

agent = create_agent(
    model=llm,
    tools=tools,
    checkpointer= st.session_state.memory,
    system_prompt="You are AgentSearch Agent, you can perform search queries and provide relevant information from the search results."
)

# Building Web Interface #
st.subheader("LangChain Agent with Search Tool")

for message in st.session_state.message:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)

query = st.chat_input("Enter your query here:")

if query:
    st.session_state.message.append({"role": "user", "content": query})
    # st.chat_message("user").markdown(query)
    response = agent.invoke(
        {"messages": [{"role": "user", "content": query}]},
        {"configurable": {"thread_id": "1"}}
    )
    answer = response["messages"][-1].content
    st.session_state.message.append({"role": "bot", "content": answer})
    # st.chat_message("bot").markdown(answer)