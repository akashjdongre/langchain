from dotenv import load_dotenv
load_dotenv()
import os

from langchain_exa import ExaSearchResults
from langchain.agents import create_agent
from langchain.tools import tool

# Initialize the ExaSearchResults tool
search_tool = ExaSearchResults(exa_api_key=os.environ["EXA_API_KEY"])

# Perform a search query
# search_results = search_tool._run(
#     query="Upcoming Cricket World Cup Schedule?",
#     num_results=3,
#     text_contents_options=True,
#     highlights=True,
# )

# print("Search Results:", search_results)

llm_agent = create_agent(
    model="claude-sonnet-4-6",
    tools=[search_tool],
    system_prompt="You are ExaSearch Agent, you can perform search queries and provide relevant information from the search results."
)

res = llm_agent.invoke({"messages": [{"role": "user", "content": "Create Azerbaijan 6 to 7 days Budget itinerary for 2 adults."}]})
result = res["messages"][-1].content
print("Agent Response:", result)