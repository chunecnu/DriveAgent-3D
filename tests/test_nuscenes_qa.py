import unittest
from unittest.mock import AsyncMock, Mock, patch

from drive_agent_3d.qa_agent import BoxRequest, CAMERAS, QASceneQuery, answer_visual_question, normalized


class VisualQuestionTest(unittest.IsolatedAsyncioTestCase):
    async def test_blind_input_has_only_question_and_six_identified_views(self):
        question = "How many cars are visible?"
        client = AsyncMock()
        client.responses.create.return_value = Mock(status="completed", output_text=" 3. ")
        with patch("drive_agent_3d.qa_agent.AsyncOpenAI") as client_class, patch(
                "drive_agent_3d.qa_agent.image_url", side_effect=lambda path: str(path)):
            client_class.return_value.__aenter__.return_value = client
            answer = await answer_visual_question(question, {name:name for name in CAMERAS}, "test-model")
        request = client.responses.create.call_args.kwargs
        self.assertNotIn("tools",request)
        self.assertEqual(len(request["input"]),1)
        content = request["input"][0]["content"]
        self.assertEqual(content[0],{"type":"input_text","text":question})
        self.assertEqual([p["text"] for p in content[1::2]],list(CAMERAS))
        self.assertEqual([p["image_url"] for p in content[2::2]],list(CAMERAS))
        self.assertEqual(normalized(answer),"3")

    async def test_incomplete_camera_set_is_rejected_before_api_call(self):
        with patch("drive_agent_3d.qa_agent.AsyncOpenAI") as client:
            with self.assertRaises(ValueError):
                await answer_visual_question("Is a bus visible?",{}, "test-model")
            client.assert_not_called()


class MultiObjectQuestionTest(unittest.TestCase):
    def setUp(self):
        boxes = [dict(id="c1",name="car",center=[2,0,0]),dict(id="c2",name="car",center=[5,0,0]),
                 dict(id="p1",name="pedestrian",center=[8,-1,0])]
        self.view = QASceneQuery({"box_source":"annotation"}, {"annotation":boxes}, ["c2"])

    def test_compound_and_separate_tool_calls_preserve_every_match(self):
        car = BoxRequest(category="car",highlight=True)
        person = BoxRequest(category="pedestrian",highlight=True)
        result = self.view.query([car,person])
        self.assertEqual(result["highlighted_ids"],["c1","p1"])
        self.assertEqual([r["count"] for r in result["results"]], [2,1])
        self.view.query([car,BoxRequest(category="bus",highlight=True)])
        self.assertEqual(self.view.selected, ["c1","p1"])
        self.assertEqual(self.view.selected_boxes(category="pedestrian")[0]["id"],"p1")

    def test_read_only_and_additive_next_turn(self):
        self.view.query([BoxRequest(category="car",nearest_count=0)])
        self.assertEqual(self.view.selected,["c2"])
        self.view.query([BoxRequest(category="car",nearest_count=2,highlight=True)],keep_previous=True)
        self.assertEqual(self.view.selected,["c2","c1"])
