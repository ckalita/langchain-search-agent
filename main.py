from itertools import chain

from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


tools = [TavilySearch()]
llm = ChatOpenAI(model="gpt-4")

react_prompt = hub.pull("hwchase17/react")

agent = create_react_agent(llm=llm, prompt=react_prompt, tools=tools)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

chain = agent_executor

def main():
    print("Hello from search-agent!")
    print("Hello Chandan")
    response = chain.invoke(
        input={
            #"input": "Who is the current president of the United States? Please provide a brief summary of their background."
            "input": "Search for 3 job openings in linkedin for backend engineer with Spring Boot experience in Bengaluru, India."
        }
    )
    print(response)


if __name__ == "__main__":
    main()
