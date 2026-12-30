from flask import Flask, render_template, request

from src.pipeline.predict_pipeline import CustomData, PredictPipeline


application = Flask(__name__)
app = application


@app.get("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")

    required_fields = (
        "gender",
        "ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
        "reading_score",
        "writing_score",
    )
    if any(not request.form.get(field) for field in required_fields):
        return (
            render_template("home.html", error="Complete all prediction fields."),
            400,
        )

    try:
        reading_score = float(request.form["reading_score"])
        writing_score = float(request.form["writing_score"])
    except (KeyError, TypeError, ValueError):
        return (
            render_template(
                "home.html", error="Enter valid reading and writing scores."
            ),
            400,
        )

    if not (0 <= reading_score <= 100 and 0 <= writing_score <= 100):
        return (
            render_template("home.html", error="Scores must be between 0 and 100."),
            400,
        )

    data = CustomData(
        gender=request.form["gender"],
        race_ethnicity=request.form["ethnicity"],
        parental_level_of_education=request.form["parental_level_of_education"],
        lunch=request.form["lunch"],
        test_preparation_course=request.form["test_preparation_course"],
        reading_score=reading_score,
        writing_score=writing_score,
    )
    prediction = PredictPipeline().predict(data.get_data_as_data_frame())
    return render_template("home.html", results=float(prediction[0]))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
