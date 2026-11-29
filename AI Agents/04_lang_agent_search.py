from dotenv import load_dotenv
load_dotenv()
import os

from langchain.agents import create_agent
from langchain.tools import tool

from langchain_agentsearch import AgentSearchTool
from langgraph.checkpoint.memory import InMemorySaver  

search = AgentSearchTool(mode="free")
# print(search.invoke({"query": "LangChain create_agent docs", "max_results": 3}))

llm_agent = create_agent(
    model="claude-sonnet-4-6",
    tools=[search],
    checkpointer=InMemorySaver(),
    system_prompt="You are AgentSearch Agent, you can perform search queries and provide relevant information from the search results."
)

# res = llm_agent.invoke({"messages": [{"role": "user", "content": "give description about website : www.upkwsjunglesafari.com"}]})
# print("Agent Response:", res["messages"][-1].content)

while True:
    user_input = input("User: ")
    if user_input.lower() in ["exit", "quit", " bye"]:
        break
    res = llm_agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        {"configurable": {"thread_id": "1"}}
        )
    print("Agent Response:", res["messages"][-1].content)