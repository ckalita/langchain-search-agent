from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schemas import AgentResponse

tools = [TavilySearch()]

llm = ChatOpenAI(model="gpt-4")
structured_llm = llm.with_structured_output(AgentResponse)

react_prompt = hub.pull("hwchase17/react")

react_prompt_with_format_instructions = PromptTemplate(
    template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
    input_variables=["input", "agent_scratchpad", "tool_names"],
).partial(format_instructions="")

agent = create_react_agent(
    llm=llm,
    prompt=react_prompt_with_format_instructions,
    tools=tools)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
extract_output = RunnableLambda(lambda x: x["output"])
chain = agent_executor | extract_output | structured_llm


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
