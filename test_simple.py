from ptsd_sentiment_pipeline import PTSDSentimentPipeline


def main():
    pipe = PTSDSentimentPipeline()
    text = (
        "Hi. How are you? Let's begin. Can you hear me? Is your microphone on? "
        "I have nightmares and feel constantly on edge."
    )
    res = pipe.predict_ptsd(text)
    print("Prediction:", res.prediction)
    print("Probability:", round(res.ptsd_probability, 3))
    print("Features:", res.features)


if __name__ == "__main__":
    main()
