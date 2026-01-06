# **Why Vectors Are the Language of Machine Learning**

### 1. Motivation

Machine learning models do not understand images, text, or graphs directly.  
They understand **numbers arranged in space**.  
Vectors are the fundamental mathematical structure that transforms real-world data into computable representations.

> **Definition 1.1** — A *vector space* $V$ over a field $\mathbb{F}$ is a set equipped with two operations: vector addition and scalar multiplication, satisfying the axioms of closure, associativity, commutativity, identity, and distributivity.

---
### 2. What Is a Vector?

**Formal Definition:**  
A vector $\mathbf{x} \in \mathbb{R}^n$ is an ordered $n$-tuple of real numbers:

$$\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix} \in \mathbb{R}^n$$

**Geometric Interpretation:**
- A **point** in $n$-dimensional Euclidean space
- A **directed arrow** from the origin to that point
- A **container** for $n$ numerical features

**Examples in Machine Learning:**
| Data Type | Vector Representation |
|-----------|----------------------|
| Image ($28 \times 28$) | $\mathbf{x} \in \mathbb{R}^{784}$ (flattened pixel intensities) |
| Word Embedding | $\mathbf{w} \in \mathbb{R}^{300}$ (semantic representation) |
| Graph Node | $\mathbf{h}_v \in \mathbb{R}^{d}$ (learned node embedding) |

In machine learning, **all data is vectorized**.

---
### 3. Why ML Requires Vector Representations

Vectors enable three fundamental operations essential to learning:

#### 3.1 Comparison via Inner Products

The **dot product** measures similarity between vectors:

$$\langle \mathbf{x}, \mathbf{y} \rangle = \mathbf{x}^\top \mathbf{y} = \sum_{i=1}^{n} x_i y_i$$

**Cosine similarity** normalizes this measure:

$$\text{sim}(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\| \cdot \|\mathbf{y}\|} = \cos(\theta)$$

where $\theta$ is the angle between vectors.

#### 3.2 Transformation via Linear Maps

Neural networks apply **affine transformations**:

$$\mathbf{y} = W\mathbf{x} + \mathbf{b}$$

where $W \in \mathbb{R}^{m \times n}$ is a weight matrix and $\mathbf{b} \in \mathbb{R}^m$ is a bias vector.

#### 3.3 Optimization via Gradients

The **gradient** is a vector of partial derivatives:

$$\nabla_{\mathbf{x}} f = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$$

This vector points in the direction of steepest ascent of $f$.

> Without vectors, learning has no geometry — and without geometry, there is no optimization.

---
### 4. The Geometry of Learning

Once data is embedded as vectors in $\mathbb{R}^n$:

| Learning Task | Geometric Interpretation |
|---------------|-------------------------|
| Training | Moving points through the space via gradient descent |
| Classification | Finding hyperplanes $\mathbf{w}^\top \mathbf{x} + b = 0$ that separate classes |
| Clustering | Identifying dense regions in vector space |
| Generalization | Ensuring smoothness in the learned manifold |

**Key Geometric Concepts:**

**Euclidean Norm (L2):**
$$\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^{n} x_i^2}$$

**Euclidean Distance:**
$$d(\mathbf{x}, \mathbf{y}) = \|\mathbf{x} - \mathbf{y}\|_2$$

**Angle Between Vectors:**
$$\theta = \arccos\left(\frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\| \|\mathbf{y}\|}\right)$$

---
### 5. Vectors as Feature Representations

Each dimension of a vector corresponds to a **feature** or **latent factor**:

$$\mathbf{x} = [x_1, x_2, \dots, x_n]^\top \in \mathbb{R}^n$$

| Domain | Feature Interpretation |
|--------|----------------------|
| Images | Pixel intensities, color channels, edge responses |
| Graphs | Node degree, centrality measures, structural embeddings |
| Language | Semantic dimensions, syntactic properties |

> **Representation Learning Hypothesis:**  
> The performance of ML models is fundamentally determined by the quality of vector representations. Learning is, in essence, learning better embeddings.

---
### 6. Vectors in Graph & Geometric Deep Learning

#### Graph Neural Networks (GNNs)

In GNNs, computation follows the **message-passing paradigm**:

$$\mathbf{h}_v^{(k+1)} = \phi\left(\mathbf{h}_v^{(k)}, \bigoplus_{u \in \mathcal{N}(v)} \psi\left(\mathbf{h}_v^{(k)}, \mathbf{h}_u^{(k)}, \mathbf{e}_{uv}\right)\right)$$

where:
- $\mathbf{h}_v^{(k)} \in \mathbb{R}^d$ is the node feature vector at layer $k$
- $\mathcal{N}(v)$ denotes the neighborhood of node $v$
- $\bigoplus$ is a permutation-invariant aggregation (e.g., sum, mean, max)
- $\phi, \psi$ are learnable functions

#### Geometric Deep Learning

In non-Euclidean settings, vectors may reside on:
- **Manifolds** $\mathcal{M}$ (e.g., spheres, hyperbolic spaces)
- **Lie Groups** $G$ (e.g., rotation groups $SO(3)$)
- **Fiber Bundles** over base spaces

The geometry of the space **constrains** permissible transformations, leading to architectures with built-in **equivariance** and **invariance** properties.

---
### 7. Key Takeaway

> Machine learning is not about data types —  
> it is about **geometry over vector spaces**.

$$\text{Data} \xrightarrow{\text{encode}} \mathbf{x} \in \mathbb{R}^n \xrightarrow{\text{transform}} \mathbf{y} \in \mathbb{R}^m \xrightarrow{\text{decode}} \text{Prediction}$$

Once you understand vectors as the atomic unit of computation, everything else in ML becomes a structured transformation within a geometric framework.

---
### References

- [A Gentle Introduction to Vectors for Machine Learning](https://machinelearningmastery.com/gentle-introduction-vectors-machine-learning/)
- [Essence of Linear Algebra — 3Blue1Brown](https://www.youtube.com/watch?v=fNk_zzaMoSs)
- [ Everything You Need to Know About VECTORS? — FloatyMonkey](https://www.youtube.com/watch?v=Ej3ZVxljJfo)

---

**Keywords:** `vectors` · `linear algebra` · `machine learning` · `deep learning` · `geometric deep learning` · `graph neural networks` · `representation learning` · `vector spaces` · `embeddings` · `neural networks`