import tensorflow as tf
import numpy as np
import pandas as pd
from tensorflow import keras # type: ignore
from tensorflow.keras.layers import SimpleRNN, Dense, Embedding   # type: ignore
from tensorflow.keras.preprocessing.text import Tokenizer   # type: ignore
from tensorflow.keras.preprocessing.sequence import pad_sequences   # type: ignore

dataset = pd.read_csv("MovieReview/IMDB_Dataset.csv")

x = dataset['review'].values
y = dataset['sentiment'].apply(lambda s: 1 if s == 'positive' else 0).values

tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
tokenizer.fit_on_texts(x)
x_sequences = tokenizer.texts_to_sequences(x)

x_padded = pad_sequences(x_sequences, maxlen=200, padding='post', truncating='post')

model = keras.Sequential([
    Embedding(input_dim=10000, output_dim=64, input_length=200),
    SimpleRNN(units=128, activation='tanh'),
    Dense(units=1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

model.fit(x_padded, y, epochs=1, batch_size=128, validation_split=0.2)

new_reviews = [
    "I absolutely loved this movie! The acting and story were fantastic.",
    "It was a bad film. I would not watch it."
]

new_sequences = tokenizer.texts_to_sequences(new_reviews)

new_padded = pad_sequences(new_sequences, maxlen=200, padding='post', truncating='post')

predictions = model.predict(new_padded)

predicted_labels = (predictions > 0.5).astype(int)

for review, label, score in zip(new_reviews, predicted_labels, predictions):
    sentiment = "Positive 😀" if label == 1 else "Negative 😞"
    print(f"\nReview: {review}\nPredicted sentiment: {sentiment} (score: {score[0]:.4f})")