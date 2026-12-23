import unittest
from unittest.mock import patch

from langchain_classic.agents import AgentExecutor
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.runnables import RunnableLambda

from tools import wiki_tool


class WikipediaToolTests(unittest.TestCase):
    def test_agent_recovers_from_invalid_arguments(self):
        def plan(inputs):
            steps = inputs["intermediate_steps"]
            if not steps:
                return AgentAction("wikipedia", {"queries": ["hammerhead shark"]}, "")
            if len(steps) == 1:
                self.assertIn('Use "query", not "queries"', steps[0][1])
                return AgentAction("wikipedia", {"query": "hammerhead shark"}, "")
            return AgentFinish({"output": steps[-1][1]}, "")

        executor = AgentExecutor(agent=RunnableLambda(plan), tools=[wiki_tool])
        with patch.object(type(wiki_tool.api_wrapper), "run", return_value="Shark facts") as run:
            self.assertEqual(executor.invoke({})["output"], "Shark facts")
            run.assert_called_once_with("hammerhead shark")


if __name__ == "__main__":
    unittest.main()
