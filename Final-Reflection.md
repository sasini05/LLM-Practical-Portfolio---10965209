# Final Reflection – Large Language Models and Generative AI

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Assessment:** Individual Practical Portfolio  
**Student:** Sasini Abeywickrama

## 1. Overall Learning Experience

Throughout this module, I developed a practical understanding of how artificial intelligence systems process language, learn from data, generate responses and interact with external information and tools. The six laboratory activities provided a gradual progression from traditional natural language processing and machine learning to transformer architectures, model fine-tuning, Retrieval-Augmented Generation (RAG) and tool-using AI agents.

At the beginning, I mainly understood language models through their ability to generate text. Through implementing and evaluating the laboratory tasks, I learned that the reliability of an AI system depends on much more than the language model itself. Data preparation, model architecture, training objectives, retrieval quality, tool execution, evaluation methods and responsible deployment all influence the final outcome.

## 2. Reflection on Laboratory Activities

### Lab 01 – Sentiment Analysis Using Traditional Machine Learning

In the first laboratory, I explored how unstructured text can be converted into numerical representations and used for machine learning. I performed text preprocessing, examined sentiment distributions and frequently occurring words, implemented Bag of Words feature extraction, and trained a Logistic Regression classifier.

The model achieved **83.03% accuracy** and an F1-score of **0.8291** on the held-out test dataset. These results demonstrated that a relatively simple machine learning approach can provide a useful baseline for text classification. However, the remaining errors also illustrated the limitations of treating text primarily as word frequencies, particularly when context, negation or more complex expressions influence sentiment.

This activity strengthened my understanding of preprocessing, feature representation, train–test separation and evaluation. It also provided a foundation for understanding why more advanced language models are needed to represent the relationships between words and their context.

### Lab 02 – Large Language Models in Everyday Life

Lab 02 was a collaborative group activity exploring the use of LLMs in everyday life. The group activity records, discussion summary, presentation and supporting materials are included in my portfolio from the group's shared work.

This activity helped me relate the theoretical concepts introduced in lectures to practical applications of generative AI. It highlighted that the usefulness of an LLM depends on how clearly a task is defined, how relevant context is provided and whether the generated response is appropriate for its intended purpose. It also encouraged consideration of issues such as misinformation, privacy, over-reliance on automated responses and the importance of human judgement.

The group-based nature of the activity reinforced the value of discussing different perspectives and maintaining clear documentation of collaborative work. I have acknowledged the shared group materials rather than presenting the group's complete output as an exclusively individual implementation.

### Lab 03 – Developing a Tiny Transformer Language Model

The third laboratory helped me understand the internal architecture of a language model by implementing a small Transformer using the TinyStories dataset. I explored character-level tokenisation, input and target sequences, token and positional embeddings, masked multi-head self-attention, feed-forward layers, residual connections and layer normalisation.

I monitored training and validation loss, generated text from prompts and experimented with changes to the training configuration. In the comparison using a common validation set and evaluation context, the enhanced model reduced character-level perplexity from **7.8948 to 4.5539** and validation loss from **2.0662 to 1.5160**.

This showed how adjustments to training data and model configuration can improve the model's ability to predict the next character. However, lower perplexity does not automatically guarantee coherent or factually correct generated text. I learned the importance of examining generated outputs alongside numerical evaluation metrics and comparing models under consistent conditions.

### Lab 04 – Fine-Tuning an LLM Using LoRA

In this laboratory, I explored parameter-efficient fine-tuning using the `Qwen/Qwen2.5-0.5B-Instruct` model. I used a fictional Campus Essentials shop dataset containing 36 question-and-answer pairs and conducted two LoRA experiments on a Google Colab Tesla T4 GPU. The second experiment used prompt–completion formatting and completion-only loss to investigate whether focusing the training objective on the desired answer would improve performance.

The manual evaluation of eight questions showed that both fine-tuning experiments produced only **two fully correct answers out of eight**. In the completion-only experiment, four answers were incorrect and two were unsupported. Therefore, the experiment did not demonstrate an improvement in factual accuracy.

Although the results were limited, this was an important learning experience. Fine-tuning changed the model's response behaviour but did not guarantee reliable domain knowledge. I learned that training loss, response fluency and factual correctness are different measures of performance. A larger and more diverse dataset, carefully selected evaluation questions and stronger error analysis would be needed before drawing conclusions about the effectiveness of the fine-tuning approach.

### Lab 05 – Retrieval-Augmented Generation and Hybrid Retrieval

The RAG laboratory introduced an alternative way to provide domain-specific knowledge without retraining a model. I developed a university question-answering application using the Computing Awards Handbook, Ollama, PDF processing, embeddings and ChromaDB. The work was extended with vector retrieval, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF) and reranking.

The 25-question benchmark demonstrated that Hybrid Retrieval with Reranking increased Recall@5 from **0.96 to 1.00** compared with the vector-only baseline. However, mean end-to-end response time increased from approximately **16.62 seconds to 20.32 seconds**. Vector Retrieval with Reranking achieved the same aggregate quality metrics as the hybrid reranked approach with slightly lower measured latency.

This result showed that a more complex retrieval architecture is not necessarily the most efficient solution. It also highlighted the importance of separating retrieval performance from answer quality. The automated keyword-match score is useful as a preliminary indicator, but it does not prove that an answer is fully factually correct. I learned to consider relevance, source grounding, response reliability and computational cost together.

### Lab 06 – Building AI Agents and Workflow Automation

The final laboratory extended the local LLM into a tool-using AI agent. I developed Python-based agents with calculator and Windows utility tools, conversation memory, persistent SQLite memory, university RAG retrieval and Google Calendar integration. The university knowledge-base indexing process was verified with **39 document chunks**.

The practical showed that tool selection and actual tool execution must be evaluated independently. During development, a calculator returned an incorrect result despite the correct tool being selected. I also encountered a conversation-history argument error and incorrectly formatted tool-call responses. These issues highlighted the need for validation, proper message handling, error recovery and verification of tool outputs.

I also explored n8n as a low-code automation platform. I successfully executed a basic workflow and configured the initial AI Agent with an Ollama Chat Model, Simple Memory and a Google Calendar retrieval node. However, the Google Calendar authentication and complete n8n integration were not finished. The final integrated university assistant, including Google Sheets, Google Docs and Gmail, also remains pending.

Rather than claiming that these tasks were completed, I recognise them as areas for future development. The experience showed that building a reliable end-to-end AI system requires both an appropriate language model and correctly configured supporting services, credentials, permissions and workflow logic.

## 3. Key Challenges and Skills Developed

Throughout the portfolio, several challenges improved my problem-solving abilities:

- **Environment configuration:** Managing Python interpreters, virtual environments, dependencies and GPU versus CPU execution strengthened my understanding of reproducible development environments.
- **Model experimentation:** Comparing baseline and modified models taught me to change configurations systematically and evaluate results rather than assume that additional complexity always improves performance.
- **Debugging:** Incorrect predictions, import issues, tool-call formatting problems and OAuth configuration difficulties demonstrated the value of inspecting error messages, intermediate outputs and actual execution behaviour.
- **Evaluation:** I learned to select appropriate evaluation methods for different tasks, including classification metrics, validation loss, perplexity, manual factual assessment, retrieval metrics and latency.
- **Project organisation:** Maintaining separate laboratory folders, notebooks, documentation, screenshots and experimental results helped me understand the importance of readable code, version control and reproducibility.

These skills are valuable not only for generative AI, but also for wider data science and software development projects.

## 4. Responsible and Ethical Use of AI

An important lesson from this module is that convincing AI-generated responses should not be treated as automatically correct. Language models can produce hallucinations, inaccurate information and potentially misleading outputs. This was particularly relevant when evaluating the fine-tuned model, the RAG application and the AI agent's tool results.

Responsible development requires careful handling of datasets and personal information, verification of generated responses, appropriate source attribution and secure storage of credentials. Agent-based systems require additional safeguards because they can perform real actions rather than simply generate text. For example, calendar modifications should require explicit authorisation and the result should be independently checked.

I also recognise the importance of academic integrity when using AI-assisted guidance for troubleshooting and documentation. Suggested solutions must be understood and tested, and collaborative or externally sourced work should be appropriately acknowledged.

## 5. Future Improvements

Based on the practical outcomes, I would prioritise the following improvements:

1. Improve text classification and generation experiments through systematic comparison and more comprehensive error analysis.
2. Expand the fine-tuning dataset and evaluate unseen questions more rigorously.
3. Extend the RAG benchmark to additional documents and manually verify answer factuality as well as retrieval quality.
4. Strengthen the validation of AI agent tool arguments, memory retrieval and external actions.
5. Complete Google Calendar authentication and end-to-end testing in n8n before integrating Google Sheets, Google Docs and Gmail.
6. Maintain clear documentation, reproducible configurations and verified practical evidence as the implementations develop.

## 6. Conclusion

Overall, this practical portfolio has significantly strengthened my understanding of Large Language Models and Generative AI, from traditional NLP foundations to advanced AI systems that combine models, retrieval, memory and external tools.

The most important learning outcome was recognising that successful AI development is not simply about achieving a working demonstration or producing fluent responses. It requires critical evaluation, systematic experimentation, accurate documentation, reliable implementation and responsible use of technology.

The module has helped me develop a stronger foundation for future work in artificial intelligence and data science. The completed experiments and the limitations identified throughout the laboratories provide a clear direction for further learning and improvement.

---

*Supporting evidence and experiment details are documented in the individual laboratory folders of this portfolio. Lab 02 is collaborative group work; the group leader's shared repository is [PUSL3205-LLM-GenAI-Practical-Portfolio](https://github.com/hesrodrigo/PUSL3205-LLM-GenAI-Practical-Portfolio).*
