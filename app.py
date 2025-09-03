from crewai import Agent, Task, Crew

topic_explainer = Agent(
    role="Topic Explainer",
    goal="Explain the research topic in simple and concise terms",
    backstory="Specialist in breaking down complex topics.",
    llm="gemini/gemini-2.0-flash"
)

literature_finder = Agent(
    role="Literature Finder",
    goal="Summarize 3-5 important recent papers on the given topic",
    backstory="Expert in scanning literature concisely.",
    llm="gemini/gemini-2.0-flash"
)

gap_analyzer = Agent(
    role="Gap Analyzer",
    goal="Identify research gaps and suggest an outline for a paper",
    backstory="Helps researchers find unexplored directions.",
    llm="gemini/gemini-2.0-flash"
)

def research_assistant(topic):
    task1 = Task(
        description=f"Explain the topic: {topic}",
        expected_output="A simple explanation of the topic",
        agent=topic_explainer
    )
    task2 = Task(
        description=f"Summarize recent literature on: {topic}",
        expected_output="3-5 concise bullet points on recent papers",
        agent=literature_finder
    )
    task3 = Task(
        description=f"Identify gaps and suggest outline for: {topic}",
        expected_output="A list of gaps and a suggested outline",
        agent=gap_analyzer
    )

    crew = Crew(
        agents=[topic_explainer, literature_finder, gap_analyzer],
        tasks=[task1, task2, task3]
    )

    results = crew.kickoff()

    print("\n🔹 Explanation\n")
    print(results.tasks_output[0].raw)

    print("\n🔹 Literature\n")
    print(results.tasks_output[1].raw)

    print("\n🔹 Gaps & Outline\n")
    print(results.tasks_output[2].raw)


if __name__ == "__main__":
    user_topic = input("Enter your research topic: ")
    research_assistant(user_topic)