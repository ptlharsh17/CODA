class SentenceBuilder:

    def __init__(self):

        self.last_prediction = ""
        self.current_sentence = ""

    def update(self, prediction):

        if prediction != self.last_prediction:

            self.current_sentence += prediction + " "

            self.last_prediction = prediction

        return self.current_sentence.strip()