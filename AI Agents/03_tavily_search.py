from dotenv import load_dotenv
load_dotenv()
import os

from langchain_tavily import TavilySearch
from langchain.agents import create_agent

tavily_search = TavilySearch(max_results=5,topic="general", tavily_api_key=os.environ["TAVILY_API_KEY"])

llm_agent = create_agent(
    model="claude-sonnet-4-6",
    tools=[tavily_search],
    system_prompt="You are Tavily Agent, you can perform search queries and provide relevant information from the search results."
)

res = llm_agent.invoke({"messages": [{"role": "user", "content": "What's today's gold rate in Mumbai, India, in INR?"}]})
print(res["messages"][-1].content)


