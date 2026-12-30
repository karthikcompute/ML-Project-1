import unittest

from app import app
from src.components.data_transformation import FEATURE_COLUMNS
from src.pipeline.predict_pipeline import CustomData


class PredictionAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()

    def test_custom_data_preserves_original_input_schema(self) -> None:
        frame = CustomData(
            gender="female",
            race_ethnicity="group B",
            parental_level_of_education="bachelor's degree",
            lunch="standard",
            test_preparation_course="none",
            reading_score=71,
            writing_score=83,
        ).get_data_as_data_frame()

        self.assertEqual(list(frame.columns), FEATURE_COLUMNS)
        self.assertEqual(frame.loc[0, "reading_score"], 71)
        self.assertEqual(frame.loc[0, "writing_score"], 83)

    def test_home_and_prediction_form_render(self) -> None:
        self.assertEqual(self.client.get("/").status_code, 200)
        response = self.client.get("/predictdata")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Student Exam Performance Prediction", response.data)

    def test_invalid_prediction_submission_returns_bad_request(self) -> None:
        self.assertEqual(
            self.client.post("/predictdata", data={}).status_code,
            400,
        )
        response = self.client.post(
            "/predictdata",
            data={
                "gender": "female",
                "ethnicity": "group B",
                "parental_level_of_education": "bachelor's degree",
                "lunch": "standard",
                "test_preparation_course": "none",
                "reading_score": "101",
                "writing_score": "74",
            },
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
