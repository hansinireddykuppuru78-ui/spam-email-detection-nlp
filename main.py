from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = ["Win money now", "Project meeting tomorrow", "Free prize"]
labels = [1, 0, 1]

cv = CountVectorizer()
X = cv.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

print(model.predict(cv.transform(["Free money"])))
