# sr-nlp-capstone_project

Member A: [Shubham]
Role: Data and baseline

Loaded and explored the GonzaloA/fake_news dataset (label balance, text lengths, duplicates, missing values).
Wrote the text cleaning pipeline.
Trained the TF-IDF + logistic regression baseline and measured accuracy, F1 and the confusion matrix.
Created the repository (nlp-capstone-<team>) and the .gitignore file.

Member B: [Naveen]
Role: Models and analysis

Built the second approach (sentence embeddings, small transformer, or LLM zero-shot) and compared it with the baseline on the same split.
Analysed the most predictive words.
Did the error analysis on 20 to 30 mistakes.
Ran the shortcut test (retrained after removing source markers such as "(Reuters)").
Wrote the results section of the README.

Member C: [Vivek]
Role: App and new data

Built the Gradio app (label, probability, influential words, handling of empty or short input).
Collected and labelled 50 to 100 recent articles and evaluated the model on them.
Wrote the "how to run the app" section of the README.
Published the app to Hugging Face Spaces (optional).
