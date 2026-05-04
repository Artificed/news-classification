# Theoretical Foundations: Bi-LSTM and DistilBERT for News Topic Classification

## 1. Text Classification in Natural Language Processing

### 1.1 What Text Classification Means

Text classification is a supervised natural language processing (NLP) task where a model receives a piece of text and assigns it to one or more predefined categories. In this project, each input is a full BBC news article, and the output is one of five topic labels: business, entertainment, politics, sport, or tech.

Formally, given a dataset:

$$D = \{(x_i, y_i)\}_{i=1}^{N}$$

where $x_i$ is a document and $y_i$ is its class label, the goal is to learn a function:

$$f(x_i) \rightarrow y_i$$

For this project, the problem is **single-label multi-class classification** because each article belongs to exactly one topic category.

### 1.2 Why News Topic Classification Is Interesting

News topic classification is interesting because it is a practical and common text analysis problem. News organizations, search engines, recommendation systems, and content management platforms need to automatically organize large numbers of articles into meaningful topic groups.

Manual categorization is possible for small collections, but it does not scale well when thousands or millions of articles are published. A machine learning model can learn category patterns from labeled examples and automatically classify new articles.

News topic classification is also suitable for comparing text models because different categories often contain different lexical, semantic, and contextual signals:

| Category | Common Topic Signals |
|---|---|
| Business | market, company, shares, profit, economy, bank |
| Entertainment | film, music, actor, award, show, celebrity |
| Politics | government, election, minister, policy, parliament |
| Sport | match, team, player, goal, coach, tournament |
| Tech | software, internet, computer, mobile, technology |

However, this also means that the dataset can sometimes be solved well by relatively simple lexical signals. Therefore, comparing Bi-LSTM and DistilBERT is useful not only to find which model performs better, but also to understand whether a more complex pretrained Transformer gives meaningful benefits over a recurrent neural network on a small, clean topic-classification dataset.

### 1.3 Why Deep Learning Is Used

Traditional text classification methods often use sparse feature representations such as Bag-of-Words or TF-IDF. These methods can be very strong for topic classification, but they do not deeply model word order or contextual meaning.

Deep learning models represent text using dense vectors and can learn more abstract linguistic patterns. In this project, two deep learning approaches are compared:

1. **Bi-LSTM**: A recurrent neural network that processes word sequences in both forward and backward directions.
2. **DistilBERT**: A pretrained Transformer-based language model fine-tuned for classification.

The comparison is theoretically meaningful because the two models represent different generations of NLP modeling:

| Aspect | Bi-LSTM | DistilBERT |
|---|---|---|
| Model family | Recurrent neural network | Transformer encoder |
| Main mechanism | Sequential hidden states | Self-attention |
| Pretraining | Usually trained from scratch or with static embeddings | Pretrained on large text corpora |
| Context representation | Context built step by step | Context modeled globally through attention |
| Expected strength | Efficient sequence modeling | Strong semantic representation and transfer learning |

---

## 2. BBC Full Text Document Classification Dataset

### 2.1 Dataset Origin

The dataset used in this project is the BBC Full Text Document Classification dataset, available through Kaggle. It is based on the BBC news dataset from the University College Dublin Machine Learning Group. The dataset contains **2,225 documents** from the BBC news website, corresponding to stories published in **2004-2005** across five topical areas.

The five class labels are:

1. Business
2. Entertainment
3. Politics
4. Sport
5. Tech

This makes the dataset appropriate for a supervised multi-class text classification experiment.

### 2.2 Dataset Composition

The commonly used BBC dataset has the following class distribution:

| Class | Number of Documents | Percentage |
|---|---:|---:|
| Business | 510 | 22.92% |
| Entertainment | 386 | 17.35% |
| Politics | 417 | 18.74% |
| Sport | 511 | 22.97% |
| Tech | 401 | 18.02% |
| **Total** | **2,225** | **100.00%** |

The dataset is not perfectly balanced, but it is also not severely imbalanced. The largest class, sport, has 511 documents, while the smallest class, entertainment, has 386 documents. This mild imbalance means that accuracy is useful, but macro-averaged precision, recall, and F1-score should also be reported.

### 2.3 Why the Dataset Fits the Assignment

This dataset fits the assignment requirements because:

1. It is clearly a **text analysis** problem.
2. It contains labeled text documents suitable for supervised learning.
3. The task can be solved using deep learning models.
4. The five classes allow multi-class classification evaluation.
5. The dataset is small enough to train and evaluate within a student project, but large enough to compare model behavior.

### 2.4 Dataset Characteristics and Expected Difficulty

The BBC dataset is relatively clean compared with noisy real-world text such as tweets, product reviews, or chat messages. Articles are written in formal English, usually with correct grammar and clear topic structure. This makes the task easier than many real-world NLP problems.

The dataset also has strong topic-specific vocabulary. For example, a sport article may contain words such as "match", "team", and "goal", while a business article may contain words such as "market", "shares", and "profit". Because of this, lexical information alone can be highly predictive.

This matters when interpreting model results. If DistilBERT only slightly outperforms Bi-LSTM, that does not necessarily mean DistilBERT is weak. It may mean the dataset is already easy enough that simpler models can learn the required topic signals.

### 2.5 Dataset Limitations

The dataset has several limitations:

1. **Small size**: With only 2,225 documents, large models can overfit if training is not controlled.
2. **Old news domain**: The articles come from 2004-2005, so some vocabulary and topic distributions may not reflect current news.
3. **Clean labels**: The labels are relatively clear, while real-world news articles can mix multiple topics.
4. **Single-domain source**: All documents come from BBC, so the model may learn BBC-specific writing patterns.
5. **Full-document length**: Articles may exceed the input length supported by Transformer models such as DistilBERT.

---

## 3. Text Preprocessing and Representation

### 3.1 Why Preprocessing Matters

Raw text cannot be directly processed by neural networks. It must be transformed into numerical representations. The preprocessing pipeline depends on the model architecture.

For Bi-LSTM, the text is usually converted into a sequence of word indices. For DistilBERT, the text is processed using the pretrained DistilBERT tokenizer, which produces subword token IDs, attention masks, and special tokens.

### 3.2 Common Dataset Preparation Steps

The general preparation steps are:

1. Load the article text and label.
2. Remove empty or duplicated entries if any exist.
3. Encode labels as integers.
4. Split the dataset into training, validation, and test sets.
5. Use a **stratified split** so that each class keeps a similar proportion across all sets.
6. Apply model-specific tokenization.

A typical split is:

| Split | Percentage | Purpose |
|---|---:|---|
| Training | 70% or 80% | Used to update model parameters |
| Validation | 10% or 15% | Used for model selection and early stopping |
| Test | 10% or 15% | Used only for final evaluation |

Using the same split for both Bi-LSTM and DistilBERT is essential. Otherwise, performance differences may come from data split differences rather than model quality.

### 3.3 Preprocessing for Bi-LSTM

A Bi-LSTM model normally uses word-level tokenization. The preprocessing pipeline may include:

1. Lowercasing text.
2. Removing excessive whitespace.
3. Tokenizing text into words.
4. Building a vocabulary from the training set.
5. Replacing rare or unseen words with an unknown token.
6. Converting each document into a sequence of integer token IDs.
7. Padding or truncating each sequence to a fixed maximum length.

The fixed maximum length is important because neural network batches require tensors of equal size. If the maximum length is too short, important article information may be removed. If it is too long, training becomes slower and may include too much noise.

A common student-project choice is to keep the first 500 to 1000 words for Bi-LSTM, depending on hardware limits.

### 3.4 Preprocessing for DistilBERT

DistilBERT uses a pretrained tokenizer, usually WordPiece tokenization. Instead of splitting text only by words, WordPiece can split rare words into smaller subword units.

For example, a rare word may be split into multiple subword tokens. This helps reduce the out-of-vocabulary problem because the model can represent unfamiliar words through known subword pieces.

DistilBERT input commonly contains:

| Component | Meaning |
|---|---|
| `input_ids` | Numerical IDs of the tokens |
| `attention_mask` | Indicates which tokens are real and which are padding |
| `[CLS]` token | Special token used to represent the full sequence for classification |
| `[SEP]` token | Special separator token |

For DistilBERT, heavy preprocessing such as stopword removal is usually avoided. This is because the pretrained model was trained on natural text, and removing words can distort the input distribution expected by the model.

### 3.5 Padding and Truncation

Padding adds special padding tokens so that all sequences in a batch have the same length. Truncation cuts sequences that exceed the maximum length.

For Bi-LSTM, sequence length is a design choice. For DistilBERT, the standard model has a maximum input length of 512 tokens. Since BBC articles can be longer than 512 tokens, truncation is a major practical limitation.

There are three possible strategies:

| Strategy | Description | Suitability |
|---|---|---|
| First 512 tokens | Keep only the beginning of the article | Easiest and acceptable for assignment |
| Head + tail | Keep the beginning and ending sections | Better for full articles |
| Chunking | Split document into chunks and aggregate predictions | More advanced but more complex |

For this assignment, first-512-token truncation is acceptable, but the limitation should be discussed in the analysis section.

---

## 4. Word Embeddings and Dense Text Representation

### 4.1 Why Embeddings Are Needed

Neural networks operate on numerical vectors, not raw words. A word embedding maps each token to a dense vector:

$$e_t = E[w_t]$$

where $w_t$ is the token index at position $t$, $E$ is the embedding matrix, and $e_t$ is the dense vector representation of the token.

Unlike one-hot encoding, embeddings can represent semantic similarity. Words that appear in similar contexts tend to have similar vectors.

### 4.2 Trainable Embeddings in Bi-LSTM

A Bi-LSTM model can use a trainable embedding layer initialized randomly:

$$X = [e_1, e_2, ..., e_T]$$

During training, the embedding matrix is updated together with the Bi-LSTM and classifier layers. This allows the model to learn word representations specific to BBC topic classification.

However, because the dataset is small, randomly initialized embeddings may not learn robust semantic relationships. This can make the Bi-LSTM more dependent on surface-level word frequency patterns.

### 4.3 Static Embeddings vs Contextual Embeddings

Bi-LSTM models usually use static embeddings. Static embeddings assign one vector to each word regardless of context.

For example, the word "apple" has the same static embedding whether it refers to a fruit or a technology company.

Static embeddings can be initialized in two ways:

1. **Randomly**, then learned from scratch on the target dataset.
2. **From pretrained vectors** such as GloVe or fastText, then optionally fine-tuned on the target dataset.

For a small dataset such as BBC news classification, randomly initialized embeddings may not learn robust semantic relationships, because the model only sees 2,225 documents during training. Pretrained embeddings already encode general word similarity learned from a large corpus, which provides a stronger starting point.

In this project, the Bi-LSTM is initialized with **pretrained GloVe 100-dimensional vectors (trainable)**. This makes the comparison with DistilBERT a clearer comparison of architectures (recurrent vs Transformer) rather than a comparison of "random initialization vs pretrained representation."

Transformer models such as DistilBERT produce contextual embeddings. The representation of a token changes depending on the surrounding words. This is one reason DistilBERT often performs better on NLP tasks, especially when context affects meaning.

---

## 5. Recurrent Neural Networks, LSTM, and Bi-LSTM

### 5.1 Recurrent Neural Networks

A recurrent neural network (RNN) processes a sequence one element at a time. At each timestep, the model updates a hidden state based on the current input and the previous hidden state:

$$h_t = \phi(W_x x_t + W_h h_{t-1} + b)$$

where:

- $x_t$ is the input at timestep $t$.
- $h_t$ is the hidden state at timestep $t$.
- $W_x$ and $W_h$ are trainable weight matrices.
- $\phi$ is a nonlinear activation function.

The hidden state acts as a memory of previous tokens. This makes RNNs suitable for sequence data such as text.

### 5.2 The Vanishing Gradient Problem

Basic RNNs struggle to learn long-range dependencies because gradients are repeatedly multiplied through many timesteps during backpropagation. This can cause gradients to become extremely small, known as the vanishing gradient problem.

In text classification, this means a basic RNN may fail to preserve important information from earlier parts of a long article.

### 5.3 Long Short-Term Memory

Long Short-Term Memory (LSTM) networks were designed to address the vanishing gradient problem. An LSTM uses gates to control how information flows through the sequence.

The main LSTM equations are:

$$i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i)$$

$$f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f)$$

$$o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o)$$

$$\tilde{c}_t = \tanh(W_c x_t + U_c h_{t-1} + b_c)$$

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

$$h_t = o_t \odot \tanh(c_t)$$

where:

| Symbol | Meaning |
|---|---|
| $i_t$ | Input gate, controls how much new information enters memory |
| $f_t$ | Forget gate, controls how much old memory is kept |
| $o_t$ | Output gate, controls how much memory becomes hidden state |
| $c_t$ | Cell state, long-term memory |
| $h_t$ | Hidden state, output representation at timestep $t$ |

The cell state allows information to flow across long sequences more effectively than in a basic RNN.

### 5.4 Bidirectional LSTM

A standard LSTM reads text from left to right. However, for classification, the full article is already available. There is no need to restrict the model to past context only.

A Bidirectional LSTM processes the sequence in two directions:

$$\overrightarrow{h_t} = LSTM_f(x_t, \overrightarrow{h_{t-1}})$$

$$\overleftarrow{h_t} = LSTM_b(x_t, \overleftarrow{h_{t+1}})$$

The final representation at each timestep is usually the concatenation of both directions:

$$h_t = [\overrightarrow{h_t}; \overleftarrow{h_t}]$$

This allows the model to use both left context and right context. For example, the meaning of a word in the middle of an article can be influenced by words before and after it.

### 5.5 Bi-LSTM Classification Architecture

A typical Bi-LSTM text classifier for this project can be represented as:

```text
Input text
  -> Tokenization
  -> Word index sequence
  -> Embedding layer
  -> Bidirectional LSTM
  -> Pooling or final hidden state
  -> Dropout
  -> Dense layer
  -> Softmax output over 5 classes
```

The final layer uses the softmax function:

$$P(y=k|x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

where $K=5$ for the five BBC categories.

### 5.6 Why Bi-LSTM Is Reasonable for This Dataset

Bi-LSTM is a reasonable model because news articles are sequences of words, and word order can affect meaning. Bidirectional processing allows the model to summarize information from the whole document.

Bi-LSTM also provides a clear deep learning baseline that is less complex than DistilBERT. This makes it useful for comparison.

### 5.7 Limitations of Bi-LSTM

Bi-LSTM has several limitations for this dataset:

1. **Limited dataset size**: Training embeddings and LSTM weights from scratch on 2,225 documents may cause overfitting.
2. **Sequential processing**: LSTM processes tokens step by step, making it slower than parallel self-attention during training.
3. **Weak transfer learning**: Unless pretrained embeddings are used, the model does not start with broad language knowledge.
4. **Long documents**: Very long articles can still be difficult to summarize into one final representation.

---

## 6. Transformer Architecture and Self-Attention

### 6.1 Why Transformers Changed NLP

Transformers were introduced as an alternative to recurrent models. Instead of processing tokens sequentially, a Transformer uses self-attention to allow each token to directly interact with every other token in the sequence.

This is useful for text classification because important category evidence can appear anywhere in the article. Self-attention allows the model to compare distant words without passing information through many recurrent steps.

### 6.2 Scaled Dot-Product Attention

Given an input sequence represented by matrix $X$, the model creates three projections:

$$Q = XW^Q$$

$$K = XW^K$$

$$V = XW^V$$

where:

- $Q$ = queries
- $K$ = keys
- $V$ = values

The attention function is:

$$Attention(Q,K,V) = softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

The term $QK^T$ measures similarity between tokens. The scaling factor $\sqrt{d_k}$ prevents dot products from becoming too large, which helps keep the softmax function stable.

### 6.3 Multi-Head Attention

Multi-head attention applies several attention operations in parallel:

$$head_i = Attention(Q_i, K_i, V_i)$$

$$MultiHead(Q,K,V) = Concat(head_1, ..., head_h)W^O$$

Each attention head can learn different relationships. One head may focus on topic words, another may focus on named entities, and another may capture broader context.

### 6.4 Positional Embeddings

Self-attention alone does not know token order. Therefore, Transformers add positional embeddings to token embeddings:

$$Z_0 = X_{token} + X_{position}$$

This allows the model to distinguish between the same words appearing in different positions.

### 6.5 Transformer Encoder for Classification

A Transformer encoder layer contains:

1. Multi-head self-attention.
2. Residual connection.
3. Layer normalization.
4. Feed-forward neural network.
5. Another residual connection and layer normalization.

For classification, the final representation of a special classification token is usually passed into a classification head.

---

## 7. BERT and DistilBERT

### 7.1 BERT as a Pretrained Language Model

BERT stands for Bidirectional Encoder Representations from Transformers. It is pretrained on large unlabeled text corpora and then fine-tuned for downstream tasks.

The key idea is that the model learns general language patterns before seeing the target dataset. For a small dataset such as BBC news classification, this is important because the model does not need to learn language understanding from scratch.

BERT is pretrained using objectives such as masked language modeling, where some tokens are hidden and the model must predict them from context. This encourages the model to learn bidirectional contextual representations.

### 7.2 DistilBERT

DistilBERT is a smaller and faster version of BERT created using knowledge distillation. In knowledge distillation, a smaller student model learns to imitate a larger teacher model.

DistilBERT is trained with a triple loss combining: (1) a distillation loss that matches the student's output distribution to the teacher BERT's distribution, (2) a masked language modeling loss similar to BERT's pretraining, and (3) a cosine embedding loss that aligns the hidden states of the student and the teacher. This combination is what allows DistilBERT to retain most of BERT's language understanding capability while using fewer parameters.

The DistilBERT paper reports that DistilBERT is approximately:

- 40% smaller than BERT-base.
- 60% faster.
- Able to retain about 97% of BERT's language understanding performance.

This makes DistilBERT suitable for student projects because it is lighter than BERT while still preserving much of BERT's strength.

### 7.3 DistilBERT for Sequence Classification

For text classification, DistilBERT can be used with a classification head:

```text
Input text
  -> DistilBERT tokenizer
  -> Token IDs + attention mask
  -> DistilBERT encoder
  -> Sequence representation
  -> Dropout
  -> Linear classification head
  -> Softmax output over 5 classes
```

The model is fine-tuned end to end. This means the pretrained DistilBERT weights are slightly adjusted to better classify BBC news topics.

### 7.4 Why DistilBERT Is Strong for This Dataset

DistilBERT is strong for this dataset because:

1. **Transfer learning**: It already contains general English language knowledge.
2. **Contextual embeddings**: Token meanings are adjusted based on surrounding words.
3. **Self-attention**: It can model relationships between distant words within the 512-token limit.
4. **Data efficiency**: Pretrained models often perform well even with limited labeled data.
5. **Efficient size**: It is lighter than BERT-base, making it more practical for limited hardware.

### 7.5 Limitations of DistilBERT

DistilBERT also has limitations:

1. **Maximum sequence length**: Standard DistilBERT uses 512 positional embeddings, so long articles must be truncated or chunked.
2. **Higher compute cost than Bi-LSTM**: Fine-tuning still requires more memory and compute than a small Bi-LSTM.
3. **Risk of overfitting**: The dataset is small, so careful learning rate selection and early stopping are needed.
4. **Reduced interpretability**: It is harder to explain DistilBERT decisions than simple lexical models.

---

## 8. Bi-LSTM vs DistilBERT for BBC News Classification

### 8.1 Theoretical Difference

Bi-LSTM and DistilBERT differ in how they represent context.

| Aspect | Bi-LSTM | DistilBERT |
|---|---|---|
| Context modeling | Sequential, hidden-state based | Global self-attention |
| Directionality | Forward and backward LSTM | Bidirectional Transformer encoder |
| Token representation | Usually static embeddings | Contextual embeddings |
| Training | Often from scratch | Fine-tuned from pretrained weights |
| Long-range dependency | Improved over RNN but still sequential | Direct token-to-token attention |
| Input length handling | Flexible but slower for long sequences | Usually limited to 512 tokens |

### 8.2 Expected Performance

DistilBERT is expected to outperform Bi-LSTM in most settings because it starts from pretrained language representations. It can recognize semantic and contextual patterns that a Bi-LSTM trained from scratch may not learn from only 2,225 documents.

However, the performance gap may not be extremely large because BBC topic classification is strongly driven by topic-specific keywords. If the article contains many words such as "match", "goal", and "player", even a simpler model can classify it as sport.

### 8.3 When Bi-LSTM Can Be Competitive

Bi-LSTM can be competitive when:

1. The dataset has clear lexical signals.
2. The vocabulary is not too large.
3. The classes are well separated.
4. The model uses dropout and early stopping.
5. Sequence length is chosen carefully.

The BBC dataset satisfies several of these conditions, so Bi-LSTM may achieve strong results even though it is less advanced than DistilBERT.

### 8.4 When DistilBERT Has the Advantage

DistilBERT has the advantage when:

1. Articles require contextual understanding.
2. Topic evidence is spread across different parts of the document.
3. Words are ambiguous and need surrounding context.
4. The training set is small and transfer learning is useful.
5. The model must generalize from limited examples.

### 8.5 Long Document Issue

The biggest practical issue for DistilBERT is document length. News articles can exceed 512 tokens. If only the first 512 tokens are used, some information may be lost.

However, news articles often contain strong topic information in the headline and opening paragraphs. Because of the inverted pyramid structure of news writing, the beginning of an article often contains the most important information. Therefore, first-512-token truncation is usually acceptable for this assignment, but it should still be reported as a limitation.

---

## 9. Training Techniques

### 9.1 Cross-Entropy Loss

Because the task is multi-class classification, the appropriate loss function is categorical cross-entropy.

For one sample, the loss is:

$$L = -\sum_{k=1}^{K} y_k \log(\hat{y}_k)$$

where:

- $K=5$ is the number of classes.
- $y_k$ is the true one-hot label.
- $\hat{y}_k$ is the predicted probability for class $k$.

For a single correct class $c$, this simplifies to:

$$L = -\log(\hat{y}_c)$$

Cross-entropy penalizes confident wrong predictions heavily, which encourages the model to assign high probability to the correct class.

### 9.2 Adam and AdamW Optimizers

Adam is commonly used for neural network training because it adapts the learning rate for each parameter using estimates of first and second moments of gradients.

The update equations are:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$$

$$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$$

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}$$

$$\hat{v}_t = \frac{v_t}{1-\beta_2^t}$$

$$\theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$$

For DistilBERT, AdamW is often preferred because it decouples weight decay from the gradient update. This is commonly used when fine-tuning Transformer models.

### 9.3 Dropout

Dropout randomly disables a fraction of neurons during training. This prevents the model from relying too heavily on specific features.

For Bi-LSTM, dropout can be applied:

1. After the embedding layer.
2. Between LSTM layers if multiple layers are used.
3. Before the final dense layer.

For DistilBERT, dropout is usually already included in the pretrained architecture and classification head.

### 9.4 Early Stopping

Early stopping monitors validation loss or validation macro-F1. Training stops when validation performance does not improve for a fixed number of epochs.

This is important for the BBC dataset because the dataset is small. Without early stopping, both models may continue improving on the training set while becoming worse on unseen data.

### 9.5 Learning Rate Selection

Learning rate is one of the most important hyperparameters.

For Bi-LSTM, learning rates such as $10^{-3}$ are commonly used with Adam.

For DistilBERT, much smaller learning rates are usually used, such as $2 \times 10^{-5}$ or $5 \times 10^{-5}$. This is because the pretrained weights should be adjusted carefully rather than changed aggressively.

### 9.6 Class Imbalance

The BBC dataset has mild class imbalance (386 entertainment documents vs 511 sport documents). Because this imbalance is small, no class-weighting or resampling is applied during training. Instead, **macro-averaged F1-score** is reported alongside accuracy so that any disparity in performance across the smaller and larger classes remains visible.

---

## 10. Evaluation Metrics

### 10.1 Accuracy

Accuracy measures the proportion of correct predictions. For multi-class single-label classification, it is simply the number of correctly classified documents divided by the total number of documents:

$$Accuracy = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}[\hat{y}_i = y_i]$$

where $N$ is the number of test documents, $y_i$ is the true label, $\hat{y}_i$ is the predicted label, and $\mathbb{1}[\cdot]$ is the indicator function.

Accuracy is easy to understand, but it can hide poor performance on smaller classes.

### 10.2 Precision, Recall, and F1-Score

For each class, precision measures how many documents predicted as that class are actually correct:

$$Precision = \frac{TP}{TP + FP}$$

Recall measures how many actual documents of that class are correctly found:

$$Recall = \frac{TP}{TP + FN}$$

F1-score balances precision and recall:

$$F1 = \frac{2 \cdot Precision \cdot Recall}{Precision + Recall}$$

### 10.3 Macro and Weighted Averages

In multi-class classification, metrics can be averaged across classes.

| Metric Type | Meaning |
|---|---|
| Macro average | Treats all classes equally regardless of size |
| Weighted average | Weights each class by its number of samples |

Macro-F1 is important because it shows whether the model performs well across all categories, not only the larger ones.

### 10.4 Confusion Matrix

A confusion matrix shows how predictions are distributed across true labels.

For five classes, it is a $5 \times 5$ table. Each row represents the actual class, and each column represents the predicted class.

The confusion matrix helps answer questions such as:

1. Are politics articles being confused with business articles?
2. Are tech articles being confused with business articles?
3. Is sport easier than the other classes?
4. Does one model make more balanced errors than the other?

### 10.5 Training and Validation Curves

Training curves show loss and accuracy over epochs. They are useful for diagnosing underfitting and overfitting.

| Pattern | Interpretation |
|---|---|
| Training loss high, validation loss high | Underfitting |
| Training loss low, validation loss high | Overfitting |
| Training and validation loss both decrease | Healthy learning |
| Validation loss increases after several epochs | Stop earlier or regularize more |

---

## 11. Expected Error Analysis

### 11.1 Likely Easy Classes

The sport class is likely to be easier because sports articles often contain very distinctive words such as "match", "goal", "player", "team", and tournament names. These words are less likely to appear in other categories.

The entertainment class may also be relatively distinct when articles mention actors, films, music, awards, or celebrities.

### 11.2 Likely Confusing Classes

Some categories may overlap:

1. **Business vs politics**: Economic policy, government spending, and regulation can contain both political and business vocabulary.
2. **Business vs tech**: Articles about technology companies can include business terms such as shares, profit, market, and company.
3. **Entertainment vs tech**: Articles about digital media, music downloads, or online platforms may contain signals from both categories.

### 11.3 How to Compare Model Errors

The comparison should not only report which model has higher accuracy. It should also explain the error patterns.

Useful analysis questions include:

1. Which classes does Bi-LSTM confuse most often?
2. Which classes does DistilBERT confuse most often?
3. Does DistilBERT improve the smaller classes?
4. Does Bi-LSTM overfit faster than DistilBERT?
5. Are both models making similar errors, suggesting dataset ambiguity?
6. Does truncation affect DistilBERT on long articles?

---

## 12. Model Suitability for the Assignment

### 12.1 Are Bi-LSTM and DistilBERT Ideal Choices?

For this assignment, Bi-LSTM and DistilBERT are suitable choices because both are deep learning models and they represent meaningfully different approaches.

However, they are not both ideal in a strict model-selection sense.

Bi-LSTM is useful as a traditional deep learning baseline, but the dataset is small and topic-driven, so it may not be the strongest practical model. DistilBERT is a stronger modern choice because it uses transfer learning, but it may be more powerful than necessary for such a clean dataset.

Therefore, the best framing is:

> Bi-LSTM and DistilBERT are suitable for a deep learning comparison. Bi-LSTM represents a recurrent sequence-modeling approach, while DistilBERT represents a pretrained Transformer approach. Their comparison shows how much benefit transfer learning and self-attention provide on a small news topic classification dataset.

### 12.2 Why a Classical Baseline Is Still Worth Mentioning

Although the assignment requires two deep learning models, a report can still mention that classical models such as TF-IDF with Logistic Regression or Linear SVM may be competitive on this dataset.

This does not replace the two required models. Instead, it shows awareness that topic classification can often be solved using lexical features.

A suitable report sentence is:

> Although classical TF-IDF-based models may perform competitively on this dataset, this project focuses on Bi-LSTM and DistilBERT because the assignment requires the implementation and comparison of two deep learning models.

---

## 13. Suggested Experimental Design

### 13.1 Controlled Comparison

To make the comparison fair, both models should use:

1. The same dataset.
2. The same train-validation-test split.
3. The same label encoding.
4. The same final evaluation metrics.
5. The same random seed if possible.

Only the model-specific preprocessing should differ.

### 13.2 Suggested Bi-LSTM Configuration

| Component | Suggested Choice |
|---|---|
| Tokenizer | Word-level tokenizer |
| Vocabulary size | 10,000 to 30,000 words |
| Sequence length | 500 to 1000 words |
| Embedding dimension | 100 to 300 |
| LSTM hidden size | 64 to 256 |
| Dropout | 0.3 to 0.5 |
| Optimizer | Adam |
| Loss | Cross-entropy |
| Epochs | 10 to 30 with early stopping |

### 13.3 Suggested DistilBERT Configuration

| Component | Suggested Choice |
|---|---|
| Tokenizer | DistilBERT tokenizer |
| Maximum length | 512 tokens |
| Model | `distilbert-base-uncased` |
| Classifier | DistilBERT sequence classification head |
| Optimizer | AdamW |
| Learning rate | $2 \times 10^{-5}$ to $5 \times 10^{-5}$ |
| Batch size | 8 to 16 depending on GPU memory |
| Epochs | 3 to 5 with early stopping |

### 13.4 Reporting Results

The final report should include a compact result table like this:

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Bi-LSTM | TBD | TBD | TBD |
| DistilBERT | TBD | TBD | TBD |

Precision and recall can be reported in a second table or in the classification report output. The analysis should explain not only which model wins, but why it wins.

---

## 14. Threats to Validity

### 14.1 Data Split Sensitivity

Because the dataset is small, results may vary depending on the train-test split. A lucky split may make one model look stronger than it really is. Using a fixed random seed and stratified splitting helps reduce this issue.

### 14.2 Hyperparameter Bias

If one model receives more tuning than the other, the comparison may be unfair. For example, if DistilBERT is carefully tuned while Bi-LSTM uses default settings, the result may reflect tuning effort rather than model architecture.

### 14.3 Truncation Bias

DistilBERT may lose information from long articles because of the 512-token limit. If important topic information appears after the first 512 tokens, the model may misclassify the article.

### 14.4 Domain Limitation

The dataset only represents BBC news articles from 2004-2005. A model trained on this dataset may not generalize perfectly to modern news, other publishers, informal text, or multilingual articles.

### 14.5 Metric Limitation

Accuracy alone is insufficient. A model may achieve high accuracy while performing worse on smaller classes. Therefore, macro-F1 and confusion matrix analysis are necessary.

---

## 15. Conclusion

The theoretical comparison between Bi-LSTM and DistilBERT is appropriate for the BBC news topic classification task. Bi-LSTM represents a traditional neural sequence modeling approach, while DistilBERT represents a modern pretrained Transformer-based approach.

Bi-LSTM is expected to learn useful topic patterns from word sequences, especially because the dataset contains clear category-specific vocabulary. However, because the dataset is small, the model may overfit or fail to learn robust semantic representations from scratch.

DistilBERT is expected to perform better because it benefits from transfer learning, contextual embeddings, and self-attention. Its main limitation is the 512-token input length, which may require truncation for long news articles.

Overall, this project is suitable for demonstrating how model architecture affects text classification performance. The most important part of the final report is not only reporting accuracy, but also explaining why the models behave differently based on their theoretical mechanisms.

---

## References

1. University College Dublin Machine Learning Group. BBC Datasets. https://mlg.ucd.ie/datasets/bbc.html
2. Al Fath Terry. BBC Full Text Document Classification. Kaggle. https://www.kaggle.com/datasets/alfathterry/bbc-full-text-document-classification
3. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735-1780.
4. Schuster, M., & Paliwal, K. K. (1997). Bidirectional Recurrent Neural Networks. IEEE Transactions on Signal Processing, 45(11), 2673-2681.
5. Vaswani, A., et al. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems.
6. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL-HLT.
7. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.
8. Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR.
9. Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR.
