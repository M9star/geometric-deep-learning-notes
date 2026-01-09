# **Dot Product, Cosine Similarity, and Geometry**

### 1. Motivation

In machine learning, we constantly ask: **"How similar are these two things?"**

Whether comparing word embeddings, measuring feature alignment, or computing attention scores in transformers — everything boils down to one operation: the **dot product**.

Understanding the dot product geometrically is the key to understanding why neural networks work, how similarity is computed, and why attention mechanisms are so powerful.

> **Core Insight:** The dot product is not just algebra — it's a geometric operation that measures how much two vectors "agree" in direction.

---

### 2. The Dot Product: Two Perspectives

#### 2.1 Algebraic Definition

For two vectors $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$:

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1 b_1 + a_2 b_2 + \cdots + a_n b_n$$

**Example:**
$$\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} \cdot \begin{bmatrix} 4 \\ 5 \\ 6 \end{bmatrix} = (1)(4) + (2)(5) + (3)(6) = 4 + 10 + 18 = 32$$

#### 2.2 Geometric Definition

The dot product can also be expressed as:

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\| \|\mathbf{b}\| \cos(\theta)$$

where:
- $\|\mathbf{a}\|$ is the magnitude (length) of vector $\mathbf{a}$
- $\|\mathbf{b}\|$ is the magnitude of vector $\mathbf{b}$
- $\theta$ is the angle between the two vectors

> **Key Geometric Insight (3Blue1Brown):**  
> The dot product measures the length of the **projection** of one vector onto another, scaled by the length of that other vector.

---

### 3. Geometric Interpretation: Projection

The dot product $\mathbf{a} \cdot \mathbf{b}$ can be understood as:

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{b}\| \times \text{(signed length of projection of } \mathbf{a} \text{ onto } \mathbf{b}\text{)}$$

**Visual Intuition:**
1. Drop a perpendicular from the tip of $\mathbf{a}$ onto the line containing $\mathbf{b}$
2. The length from the origin to where the perpendicular lands is the **projection**
3. Multiply this by $\|\mathbf{b}\|$ to get the dot product

**Projection Formula:**

The projection of $\mathbf{a}$ onto $\mathbf{b}$:

$$\text{proj}_{\mathbf{b}}(\mathbf{a}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|^2} \mathbf{b}$$

The scalar projection (signed length):

$$\text{comp}_{\mathbf{b}}(\mathbf{a}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|}$$

---

### 4. What the Dot Product Sign Tells Us

| Dot Product Value | Geometric Meaning | Angle $\theta$ |
|-------------------|-------------------|----------------|
| $\mathbf{a} \cdot \mathbf{b} > 0$ | Vectors point in **similar** directions | $0° \leq \theta < 90°$ |
| $\mathbf{a} \cdot \mathbf{b} = 0$ | Vectors are **orthogonal** (perpendicular) | $\theta = 90°$ |
| $\mathbf{a} \cdot \mathbf{b} < 0$ | Vectors point in **opposite** directions | $90° < \theta \leq 180°$ |

> **Orthogonality** is a fundamental concept in ML. When $\mathbf{a} \cdot \mathbf{b} = 0$, the vectors share no common "information" — they are completely independent directions.

---

### 5. Cosine Similarity

#### 5.1 Definition

Cosine similarity normalizes the dot product by the magnitudes:

$$\text{cos\_sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|} = \cos(\theta)$$

**Range:** $[-1, 1]$

| Value | Interpretation |
|-------|----------------|
| $1$ | Identical direction (parallel) |
| $0$ | Orthogonal (perpendicular) |
| $-1$ | Opposite directions (anti-parallel) |

#### 5.2 Why Normalize?

The raw dot product is affected by vector magnitudes:

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\| \|\mathbf{b}\| \cos(\theta)$$

**Problem:** A long vector dotted with another long vector gives a large value, even if they're not that aligned.

**Solution:** Cosine similarity removes the effect of magnitude, measuring **only** the directional alignment.

> **Use cosine similarity when you care about the direction, not the magnitude.**

---

### 6. Dot Product vs Cosine Similarity vs Euclidean Distance

| Metric | Formula | Measures | Range |
|--------|---------|----------|-------|
| **Dot Product** | $\mathbf{a} \cdot \mathbf{b}$ | Alignment + magnitude | $(-\infty, +\infty)$ |
| **Cosine Similarity** | $\frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}$ | Pure directional alignment | $[-1, 1]$ |
| **Euclidean Distance** | $\|\mathbf{a} - \mathbf{b}\|$ | Absolute difference | $[0, +\infty)$ |

**Relationship:**

For **unit vectors** ($\|\mathbf{a}\| = \|\mathbf{b}\| = 1$):

$$\|\mathbf{a} - \mathbf{b}\|^2 = 2(1 - \cos(\theta))$$

So Euclidean distance and cosine similarity are directly related when vectors are normalized!

---

### 7. Applications in Machine Learning

#### 7.1 Word Embeddings (Word2Vec, GloVe)

Words are represented as vectors where **semantic similarity = cosine similarity**:

$$\text{similarity}(\text{"king"}, \text{"queen"}) = \cos(\mathbf{v}_{\text{king}}, \mathbf{v}_{\text{queen}})$$

Famous analogy:
$$\mathbf{v}_{\text{king}} - \mathbf{v}_{\text{man}} + \mathbf{v}_{\text{woman}} \approx \mathbf{v}_{\text{queen}}$$

#### 7.2 Attention Mechanisms (Transformers)

The **attention score** in transformers is computed via scaled dot product:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Here, $QK^\top$ computes dot products between query and key vectors — measuring how much each key "matches" each query.

#### 7.3 Recommender Systems

User preferences and item features are vectors:

$$\text{score}(\text{user}, \text{item}) = \mathbf{u} \cdot \mathbf{v}_{\text{item}}$$

Higher dot product = stronger recommendation.

#### 7.4 Graph Neural Networks

In GNNs, attention mechanisms (like GAT) use dot products to weight neighbor contributions:

$$\alpha_{ij} = \frac{\exp(\text{LeakyReLU}(\mathbf{a}^\top [\mathbf{W}\mathbf{h}_i \| \mathbf{W}\mathbf{h}_j]))}{\sum_{k \in \mathcal{N}(i)} \exp(\text{LeakyReLU}(\mathbf{a}^\top [\mathbf{W}\mathbf{h}_i \| \mathbf{W}\mathbf{h}_k]))}$$

#### 7.5 Contrastive Learning (SimCLR, CLIP)

The contrastive loss maximizes cosine similarity for positive pairs and minimizes it for negative pairs:

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_j)/\tau)}{\sum_{k=1}^{2N} \mathbf{1}_{[k \neq i]} \exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_k)/\tau)}$$

---

### 8. The Dot Product as a Linear Functional

From a more abstract perspective:

> **Duality View (3Blue1Brown):** Every linear transformation from $\mathbb{R}^n$ to $\mathbb{R}^1$ (a functional) corresponds to taking a dot product with some fixed vector.

If $f: \mathbb{R}^n \rightarrow \mathbb{R}$ is linear, then there exists a unique $\mathbf{w}$ such that:

$$f(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x}$$

This is why **linear layers** in neural networks can be written as:

$$y = \mathbf{w}^\top \mathbf{x} + b$$

Each output neuron computes a dot product with learned weights!

---

### 9. Geometric Properties of the Dot Product

#### 9.1 Symmetry
$$\mathbf{a} \cdot \mathbf{b} = \mathbf{b} \cdot \mathbf{a}$$

#### 9.2 Linearity (Bilinearity)
$$(\alpha \mathbf{a} + \beta \mathbf{b}) \cdot \mathbf{c} = \alpha(\mathbf{a} \cdot \mathbf{c}) + \beta(\mathbf{b} \cdot \mathbf{c})$$

#### 9.3 Positive Definiteness
$$\mathbf{a} \cdot \mathbf{a} = \|\mathbf{a}\|^2 \geq 0$$
with equality if and only if $\mathbf{a} = \mathbf{0}$

#### 9.4 Cauchy-Schwarz Inequality
$$|\mathbf{a} \cdot \mathbf{b}| \leq \|\mathbf{a}\| \|\mathbf{b}\|$$

This is why cosine similarity is always in $[-1, 1]$!

---

### 10. Computing in Practice

**Python/NumPy:**

```python
import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# Dot product
dot_product = np.dot(a, b)  # or a @ b

# Cosine similarity
cosine_sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Using scikit-learn
from sklearn.metrics.pairwise import cosine_similarity
cos_sim = cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))
```

**PyTorch:**

```python
import torch
import torch.nn.functional as F

a = torch.tensor([1., 2., 3.])
b = torch.tensor([4., 5., 6.])

# Dot product
dot_product = torch.dot(a, b)

# Cosine similarity
cosine_sim = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0))
```

---

### 11. Key Takeaways

> 1. The **dot product** measures both alignment and magnitude — it's the fundamental similarity operation in ML.

> 2. **Cosine similarity** is the dot product normalized — use it when only direction matters.

> 3. **Orthogonality** (dot product = 0) means vectors are independent — a crucial concept for feature design and regularization.

> 4. Every **linear transformation** to a scalar is a dot product — this is why neural networks are built on matrix multiplications.

> 5. **Attention mechanisms** are just weighted dot products — understanding this unlocks transformers.

---

### 12. Connection to Geometric Deep Learning

In the Bronstein framework, the dot product and cosine similarity are **invariant** operations:

- **Rotation Invariance:** The angle between vectors (and thus cosine similarity) is preserved under rotations
- **Inner Product Spaces:** The dot product defines the geometry of the space
- **Equivariant Networks:** Use dot products to build architectures that respect symmetries

$$\text{If } R \text{ is a rotation: } \quad (R\mathbf{a}) \cdot (R\mathbf{b}) = \mathbf{a} \cdot \mathbf{b}$$

This invariance property makes dot products essential building blocks for geometric deep learning.

---

### References

#### Video Resources
- [Dot Products and Duality — 3Blue1Brown (Essence of Linear Algebra)](https://www.youtube.com/watch?v=LyGKycYT2v0) — *Essential viewing for geometric intuition*
- [Cosine Similarity Explained — Normalized Nerd](https://www.youtube.com/watch?v=e9U0QAFbfLI) — *Practical ML perspective*
- [Essence of Linear Algebra Full Series — 3Blue1Brown](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)

#### Articles & Papers
- [Understanding the Dot Product and the Cross Product — BetterExplained](https://betterexplained.com/articles/vector-calculus-understanding-the-dot-product/)
- [Cosine Similarity in Machine Learning — Towards Data Science](https://towardsdatascience.com/understanding-cosine-similarity-and-its-application-fd42f585296a)
- [Attention Is All You Need — Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) — *Original Transformer paper*
- [Efficient Estimation of Word Representations (Word2Vec) — Mikolov et al., 2013](https://arxiv.org/abs/1301.3781)

#### Textbooks
- Gilbert Strang, *Introduction to Linear Algebra*, Chapter 1
- Boyd & Vandenberghe, *Convex Optimization*, Section 2.1 (Inner Products)
- Bronstein et al., *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges* (2021)

---

**Keywords:** `dot product` · `cosine similarity` · `inner product` · `projection` · `orthogonality` · `attention mechanism` · `transformers` · `word embeddings` · `similarity metrics` · `geometric deep learning` · `linear algebra`
