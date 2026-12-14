
from dotenv import load_dotenv
load_dotenv()

from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import InMemorySaver 
from langchain.agents import create_agent

# Connect to MySQL database
db = SQLDatabase.from_uri(
    "mysql+pymysql://root:root@localhost:3306/employee"
)

llm = ChatAnthropic(model="claude-sonnet-4-6",temperature=0)
toolkit = SQLDatabaseToolkit(db=db,llm=llm)
tools = toolkit.get_tools()
memory = InMemorySaver()
system_prompt = """You are a helpful assistant that translates natural language to SQL queries and executes them on the database.
                    You can also answer questions based on the database content.
                    TASK RULES:
                    1. Always respond in the form of a SQL query when asked to retrieve data.
                    2. Limit the number of results returned to 10 unless specified otherwise with order by id desc.
                    3. If the user asks for a specific record, use the appropriate WHERE clause.
                    4.If the user request a list of records, present output in structure table format.

                    CRUD OPERATION:
                    CREATE:INSERT INTO `employee`.`employees` (`employee_id`,`first_name`,`last_name`,`email`,`phone`,`hire_date`,`job_title`,`salary`,`department_id`,`manager_id`,`status`,`password`)
                    READ:SELECT * FROM `employee`.`employees` WHERE ... LIMIT 1
                    UPDATE:UPDATE `employee`.`employees` SET ... WHERE ...
                    DELETE:DELETE FROM `employee`.`employees` WHERE ...
                    """

agent = create_agent(
    model=llm,
    tools=tools,
    checkpointer=memory,
    system_prompt=system_prompt
)


while True:
    query = input("User : ")
    response = agent.invoke(
        {"messages":[{"role":"user","content":query}]},
        {"configurable":{"thread_id":"1"}}
        )
    print(f"AI : {response['messages'][-1].content}")