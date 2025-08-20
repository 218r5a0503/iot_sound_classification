
---

````markdown
# 🎧 ACDNet - Acoustic Classification Deep Network

A Convolutional Neural Network (CNN), which is a type of deep learning model especially good at finding patterns in data like images or, in this case, audio. The model is named ACDNet, which likely stands for something like Acoustic Scene/Event Detection Network (Acoustic Classification Deep Network).

At a high level, the code builds the network layer by layer, much like stacking Lego bricks. It's designed to take a long sequence of data (`i_len`), process it through several stages to extract meaningful features, and finally classify it into one of `n_cls` categories.

The architecture has three main parts:
1. **SFEB (Spectral Feature Extraction Block)**: This part processes the initial raw input.
2. **TFEB (Temporal Feature Extraction Blocks)**: A series of repeating blocks that analyze the features from the SFEB.
3. **Output Block**: This part takes all the processed features and makes a final prediction.

---

## 🧠 Roles of the SFEB and TFEB blocks

Think of this network like an assembly line for understanding sound.

### SFEB (Spectral Feature Extraction Block)
- This is the first station. It takes the raw audio signal and acts like a specialized ESC classifier.
- Its job is to break the complex sound down and extract basic "spectral" features — think of these as the fundamental frequencies and textures that make up the sound.

### TFEB (Temporal Feature Extraction Blocks)
- These are the next stations on the line.
- They receive the features from the SFEB and look for patterns over time. If the SFEB identifies individual notes, the TFEB's job is to recognize the sound (dog, clock_tik etc.) they form.
- There are several TFEB blocks in a row, with each one looking for more complex and longer-term patterns than the last.

---

## 🔍 SFEB (Spectral Feature Extraction Block)

Its goal is to take the raw input and find basic features. Let’s look at it piece by piece to see how it works.

```python
# SFEB
model.add(layers.Input(shape=(1, i_len, 1)))
model.add(layers.Conv2D(x, (1, 9), strides=(1, 2), padding="valid", use_bias=False))
model.add(layers.BatchNormalization()); model.add(layers.ReLU())

model.add(layers.Conv2D(x * (2**3), (1, 5), strides=(1, 2), padding="valid", use_bias=False))
model.add(layers.BatchNormalization()); model.add(layers.ReLU())

model.add(layers.MaxPooling2D(pool_size=(1, SFEB_PS), strides=(1, SFEB_PS)))
model.add(layers.Permute((3, 2, 1)))
````

### Input Layer

* Shape: (1, `i_len`, 1)
* Treats 1D audio as a 2D image:

  * Height: 1 pixel
  * Width: `i_len` pixels
  * Channels: 1 (grayscale)

---

## 🌀 Convolutional 2D - The "1D" Convolutions

```python
model.add(layers.Conv2D(x, (1, 9), strides=(1, 2), ...))
model.add(layers.Conv2D(x * (2**3), (1, 5), strides=(1, 2), ...))
```

* **Kernel (1, 9)**: A filter that is 1 pixel tall and 9 wide. Moves left-right only.
* **Strides (1, 2)**: Moves 2 pixels right — quickly reduces input size.

---

## 📉 MaxPooling2D in SFEB

Summarizes features:

* Uses: `MaxPooling2D(pool_size=(1, 49), strides=(1, 49))`
* Condenses 49 data points into the **maximum** one.
* Reduces data size and emphasizes important patterns.

---

## 🔁 Permute

```python
model.add(layers.Permute((3, 2, 1)))
```

* Rearranges dimensions from (1, width, channels) → (channels, width, 1)
* Transforms the data into a 2D “image” (features × time)
* Prepares for 2D convolutions in the next stage

---

## ⏳ TFEB (Temporal Feature Extraction Blocks)

### Code:

```python
# First TFEB block
model.add(layers.Conv2D(x * (2**2), (3, 3), padding="same", ...))
model.add(layers.BatchNormalization()); model.add(layers.ReLU())
model.add(layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))

# Second TFEB block
model.add(layers.Conv2D(x * (2**3), (3, 3), padding="same", ...))
model.add(layers.BatchNormalization()); model.add(layers.ReLU())
model.add(layers.Conv2D(x * (2**3), (3, 3), padding="same", ...))
model.add(layers.BatchNormalization()); model.add(layers.ReLU())
model.add(layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
```

* Each block = Conv → BN → ReLU → Pool
* Learns patterns over time and feature maps

### Shape Transitions:

1. Shape (H×W) gets **smaller** after each pooling
2. Depth (channels) gets **larger** after each conv

---

## 🏁 Output Block

```python
model.add(layers.Dropout(0.2))
model.add(layers.Conv2D(n_cls, (1, 1), strides=(1, 1), padding="same", use_bias=False))
model.add(layers.BatchNormalization()); model.add(layers.ReLU())

model.add(layers.AveragePooling2D(pool_size=(2, 4), strides=(2,4)))

model.add(layers.Flatten())
model.add(layers.Dense(n_cls, activation='softmax'))
```

* Dropout: Helps with regularization
* 1×1 Conv: Reduces feature maps to class logits
* AvgPooling: Reduces 2×4 → 1×1
* Flatten → Dense → Softmax = final classification

---

## 🧮 Final Prediction (Softmax)

* **Dense layer** looks at all final features
* **Softmax** turns scores into probabilities (all values between 0 and 1, sum to 1)

Example Output:

```
[0.05, 0.1, 0.05, 0.7, 0.02, ...]
```

→ Model is 70% confident it's the 4th class.

---

## 🧑‍🏫 Model Training

Training process = like teaching with flashcards.

1. **Loss Function**: Measures how wrong the prediction is.
2. **Optimizer**: Adjusts model weights to reduce the loss.
3. **Data**: A large set of audio samples and labels.

---

## ⚙️ ReLU - The On/Off Switch

* ReLU = Rectified Linear Unit
* Rule:

  * Positive → keep it
  * Zero or Negative → turn into 0

Why it's important:

* Adds **non-linearity**
* Without ReLU, stacked layers would still be a linear model.
* Real-world sound is complex → non-linear patterns are essential

---

## 📦 What this function is

`create_acdnet(...)` builds a CNN for 1-D sequences (e.g., audio waveforms).

It treats the sequence as a tiny “image” with 1 row × i\_len columns × 1 channel, then:

* **SFEB** = 1D-style Conv2D layers along time
* **Permute** = rearranges axes for 2D-like feature map
* **TFEB blocks** = Conv3x3 + Pool to go deeper
* **Head** = dropout → 1×1 conv → average pool → flatten → softmax

---

## 📘 Arguments (plain English)

* `i_len`: input sequence length (number of time steps).
* `n_cls`: number of classes (final softmax size).
* `x`: a base number of filters; later layers scale as x \* 2\*\*k.
* `SFEB_PS`: pooling size used once after the first two convs
* `TFEB_PS`: list of 6 pooling factors (e.g., \[2, 2, 2, 2, 2, 2])

---

## 🧾 Practical Tips

1. **Input shape**: reshape to (batch, 1, i\_len, 1)

```python
X = X.reshape((X.shape[0], 1, i_len, 1)).astype("float32")
```

2. **Dynamic Final Pooling**

```python
model.add(layers.GlobalAveragePooling2D())
model.add(layers.Dense(n_cls, activation="softmax"))
```

3. **Model Compilation**

```python
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

4. **Batch Size**: Typical range = 16–64

---

## 📐 Final Shape Table (i\_len=30225, x=8)

\| Stage


\| Shape (HxWxC)          |
\|----------------------------------|-------------------------|
\| Input                            | 1 × 30225 × 1           |
\| Conv2D(1x9, x)                   | 1 × 15109 × 8           |
\| Conv2D(1x5, x\*8)                 | 1 × 7553 × 64           |
\| MaxPooling2D(1x49)               | 1 × 154 × 64            |
\| Permute                          | 64 × 154 × 1            |
\| TFEB Blocks (x6)                 | progressively → 2×4×512 |
\| Conv2D(1x1, n\_cls)               | 2 × 4 × n\_cls           |
\| AvgPool(2x4)                     | 1 × 1 × n\_cls           |
\| Flatten                          | n\_cls                   |
\| Dense (softmax)                  | n\_cls                   |

---
