from dotenv import load_dotenv
load_dotenv()
import os

from langchain.agents import create_agent
from langchain.tools import tool

from langchain_agentsearch import AgentSearchTool

search = AgentSearchTool(mode="free")
# print(search.invoke({"query": "LangChain create_agent docs", "max_results": 3}))

llm_agent = create_agent(
    model="claude-sonnet-4-6",
    tools=[search],
    system_prompt="You are AgentSearch Agent, you can perform search queries and provide relevant information from the search results."
)

res = llm_agent.invoke({"messages": [{"role": "user", "content": "Which are website available to book Jungle Safari in Maharashtra, India?"}]})

print("Agent Response:", res["messages"][-1].content)