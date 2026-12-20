"""
deep_mlp_demo.py
================
Deep MLP explanation script - SkillMatch AI
Shows every step: Forward Pass, Backprop, Training Loop

Run:
    python deep_mlp_demo.py
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np

print("=" * 60)
print("   Deep MLP من numpy — شرح خطوة بخطوة")
print("=" * 60)

# ============================================================
# 1. البيانات
# ============================================================
print("\n[1] البيانات التجريبية")
print("-" * 40)

# كل صف = وظيفة، كل عمود = مهارة (0=غائبة، 1=موجودة)
X = np.array([
    [1, 1, 1, 0, 0, 0],   # Python + SQL + ML      → IT
    [1, 0, 1, 1, 0, 0],   # Python + ML + Data     → IT
    [0, 1, 0, 1, 0, 0],   # SQL + Data             → IT
    [0, 0, 0, 0, 1, 1],   # Leadership + Budget    → Management
    [0, 0, 0, 0, 1, 0],   # Leadership             → Management
    [0, 0, 0, 1, 1, 1],   # Data + Leadership + Budget → Management
], dtype=np.float32)

y            = np.array([0, 0, 0, 1, 1, 1])
skill_names  = ["Python", "SQL", "ML", "Data Analysis", "Leadership", "Budget"]
class_names  = ["IT", "Management"]

print(f"  Samples  : {X.shape[0]}")
print(f"  Features : {X.shape[1]} مهارة")
print(f"  Classes  : {class_names}")

# ============================================================
# 2. المعمارية والأوزان
# ============================================================
print("\n[2] المعمارية (Architecture)")
print("-" * 40)

layer_sizes = [6, 16, 8, 2]
print("  Input(6) → Dense(16)+ReLU+Dropout → Dense(8)+ReLU+Dropout → Softmax(2)")

rng = np.random.default_rng(42)
weights, biases, vW, vB = [], [], [], []

for i in range(len(layer_sizes) - 1):
    fan_in  = layer_sizes[i]
    fan_out = layer_sizes[i + 1]
    std = np.sqrt(2.0 / fan_in)          # He Initialization
    W   = rng.normal(0, std, (fan_in, fan_out)).astype(np.float32)
    b   = np.zeros(fan_out, dtype=np.float32)
    weights.append(W)
    biases.append(b)
    vW.append(np.zeros_like(W))
    vB.append(np.zeros_like(b))
    params = fan_in * fan_out + fan_out
    print(f"  Layer {i+1}: ({fan_in}×{fan_out})  std={std:.3f}  params={params}")

# ============================================================
# 3. دوال التنشيط
# ============================================================
print("\n[3] دوال التنشيط")
print("-" * 40)

def relu(x):
    """ ReLU: f(x) = max(0, x) """
    return np.maximum(0.0, x)

def relu_grad(x):
    """ مشتقة ReLU: 1 إذا x>0 وإلا 0 """
    return (x > 0).astype(np.float32)

def softmax(x):
    """ Softmax: يحول الأرقام لاحتمالات مجموعها 1 """
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

test = np.array([[-1.0, 0.0, 2.0, 4.0]])
print(f"  ReLU([-1, 0, 2, 4])        = {relu(test)[0]}")
print(f"  Softmax([1, 2, 3, 4])      = {softmax(np.array([[1.,2.,3.,4.]]))[0].round(3)}")
print(f"  مجموع Softmax              = {softmax(np.array([[1.,2.,3.,4.]]))[0].sum():.1f}")

# ============================================================
# 4. Dropout
# ============================================================
print("\n[4] Dropout (يمنع Overfitting)")
print("-" * 40)
print("  أثناء التدريب: نطفي 30% من النيورونات عشوائياً")
print("  أثناء التنبؤ:  كل النيورونات شغالة")

def dropout_mask(shape, rate, training):
    if not training:
        return np.ones(shape, dtype=np.float32)
    mask = (rng.random(shape) > rate).astype(np.float32)
    return mask / (1.0 - rate)   # inverted dropout

example = np.array([[0.5, 0.8, 0.3, 0.9, 0.1, 0.7, 0.4, 0.6]])
mask    = dropout_mask(example.shape, 0.3, training=True)
print(f"  قبل Dropout: {example[0]}")
print(f"  بعد Dropout: {(example * mask)[0].round(2)}")

# ============================================================
# 5. Forward Pass
# ============================================================
print("\n[5] Forward Pass (التمرير للأمام)")
print("-" * 40)
print("  المعادلة: z = X @ W + b  ثم  a = ReLU(z)")

def forward(X, training=False, dropout_rate=0.3):
    activations, pre_acts, masks = [X], [], []
    for i, (W, b) in enumerate(zip(weights, biases)):
        z       = activations[-1] @ W + b
        is_last = (i == len(weights) - 1)
        pre_acts.append(z)
        if is_last:
            a = softmax(z)
            masks.append(None)
        else:
            a = relu(z)
            m = dropout_mask(a.shape, dropout_rate, training)
            a = a * m
            masks.append(m)
        activations.append(a)
    return activations, pre_acts, masks

acts, _, _ = forward(X[:1], training=False)
print(f"\n  Input  (مهارات الوظيفة الأولى) : {X[0]}")
print(f"  Layer1 (بعد ReLU) أول 4 قيم   : {acts[1][0][:4].round(3)}")
print(f"  Layer2 (بعد ReLU) أول 4 قيم   : {acts[2][0][:4].round(3)}")
print(f"  Output (احتمالات)               : {acts[-1][0].round(3)}")
print(f"  → الفئة المتوقعة               : {class_names[acts[-1][0].argmax()]}")

# ============================================================
# 6. Cross-Entropy Loss
# ============================================================
print("\n[6] دالة الخسارة — Cross-Entropy")
print("-" * 40)
print("  Loss = -log(P(الفئة الصحيحة))")
print("  كلما قلّ الـ Loss كلما كان الموديل أدق")

def cross_entropy(probs, y):
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-9).mean())

acts_all, _, _ = forward(X, training=False)
print(f"  Loss قبل التدريب: {cross_entropy(acts_all[-1], y):.4f}")

# ============================================================
# 7. Backpropagation
# ============================================================
print("\n[7] Backpropagation (الانتشار للخلف)")
print("-" * 40)
print("  بنحسب gradient كل layer بالترتيب العكسي:")
print("  δ_out    = Softmax_output - y_true")
print("  δ_hidden = (δ_next @ W.T) × ReLU'(z)")

def backward(activations, pre_acts, masks, y_batch, l2=1e-4):
    n  = len(y_batch)
    gW = [np.zeros_like(W) for W in weights]
    gb = [np.zeros_like(b) for b in biases]
    delta = activations[-1].copy()
    delta[np.arange(n), y_batch] -= 1.0
    delta /= n
    for i in reversed(range(len(weights))):
        gW[i] = activations[i].T @ delta + l2 * weights[i]
        gb[i] = delta.sum(axis=0)
        if i > 0:
            delta = delta @ weights[i].T
            delta *= relu_grad(pre_acts[i - 1])
            if masks[i - 1] is not None:
                delta *= masks[i - 1]
    return gW, gb

acts_b, pre_b, masks_b = forward(X, training=True)
gW, gb = backward(acts_b, pre_b, masks_b, y)
print(f"  Gradient W[0] max abs: {abs(gW[0]).max():.4f}")
print(f"  Gradient W[1] max abs: {abs(gW[1]).max():.4f}")

# ============================================================
# 8. SGD + Momentum
# ============================================================
print("\n[8] تحديث الأوزان — SGD + Momentum")
print("-" * 40)
print("  v = 0.9 × v_prev  -  lr × gradient")
print("  W = W + v")

lr, momentum = 0.05, 0.9

def update(gW, gb):
    for i in range(len(weights)):
        vW[i] = momentum * vW[i] - lr * gW[i]
        vB[i] = momentum * vB[i] - lr * gb[i]
        weights[i] += vW[i]
        biases[i]  += vB[i]

# ============================================================
# 9. حلقة التدريب
# ============================================================
print("\n[9] حلقة التدريب (Training Loop)")
print("-" * 40)
print(f"  lr={lr} | momentum={momentum} | dropout=30% | patience=8")
print()

best_loss, no_improve = float("inf"), 0

for epoch in range(60):
    perm = rng.permutation(len(X))
    for start in range(0, len(X), 3):
        idx = perm[start:start + 3]
        Xb, yb  = X[idx], y[idx]
        a, p, m = forward(Xb, training=True)
        gW, gb  = backward(a, p, m, yb)
        update(gW, gb)

    acts_all, _, _ = forward(X, training=False)
    loss = cross_entropy(acts_all[-1], y)
    acc  = (acts_all[-1].argmax(axis=1) == y).mean()

    if epoch < 3 or (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:3d} | Loss: {loss:.4f} | Accuracy: {acc*100:.0f}%")

    if loss < best_loss - 1e-4:
        best_loss, no_improve = loss, 0
    else:
        no_improve += 1
    if no_improve >= 8:
        print(f"\n  ← Early Stopping عند Epoch {epoch+1}")
        break

# ============================================================
# 10. النتائج النهائية
# ============================================================
print("\n[10] النتائج النهائية")
print("-" * 40)
acts_final, _, _ = forward(X, training=False)
y_pred = acts_final[-1].argmax(axis=1)
acc    = (y_pred == y).mean()

print(f"  Accuracy : {acc*100:.0f}%")
print(f"  Best Loss: {best_loss:.4f}")
print()

for i in range(len(X)):
    probs   = acts_final[-1][i]
    pred    = probs.argmax()
    mark    = "✓" if pred == y[i] else "✗"
    skills  = [skill_names[j] for j in range(len(X[i])) if X[i][j] > 0]
    print(f"  {mark} الحقيقي: {class_names[y[i]]:12s} "
          f"→ المتوقع: {class_names[pred]:12s} "
          f"({probs[pred]*100:.0f}%)  "
          f"| {', '.join(skills)}")

# ============================================================
# 11. تجربة مستخدم جديد
# ============================================================
print("\n[11] تنبؤ على مستخدم جديد")
print("-" * 40)

test_cases = [
    ([1, 1, 1, 1, 0, 0], "مطور بيانات"),
    ([0, 0, 0, 0, 1, 1], "مدير مشروع"),
    ([1, 0, 1, 0, 1, 0], "تقني/مدير"),
]

for skills_vec, name in test_cases:
    X_new    = np.array([skills_vec], dtype=np.float32)
    acts_new, _, _ = forward(X_new, training=False)
    probs    = acts_new[-1][0]
    pred     = probs.argmax()
    skills   = [skill_names[j] for j in range(len(skills_vec)) if skills_vec[j]]
    print(f"  {name} ({', '.join(skills)})")
    print(f"  → {class_names[pred]} | IT: {probs[0]*100:.0f}% | Management: {probs[1]*100:.0f}%")
    print()

# ============================================================
# 12. ملخص
# ============================================================
print("[12] ملخص المعمارية")
print("-" * 40)
total = sum(W.size + b.size for W, b in zip(weights, biases))
steps = [
    ("Input",   f"{layer_sizes[0]} neurons",          "مهارات المستخدم"),
    ("Layer 1", f"{layer_sizes[0]}→{layer_sizes[1]}", "ReLU + Dropout 30%"),
    ("Layer 2", f"{layer_sizes[1]}→{layer_sizes[2]}", "ReLU + Dropout 30%"),
    ("Output",  f"{layer_sizes[2]}→{layer_sizes[3]}", "Softmax → احتمالات"),
]
for name, arch, desc in steps:
    print(f"  {name:8s} : {arch:10s} | {desc}")
print(f"\n  Parameters   : {total}")
print(f"  Loss         : Cross-Entropy")
print(f"  Optimizer    : SGD + Momentum")
print(f"  Regularize   : Dropout + Early Stopping")
print(f"  Init         : He Initialization")

print("\n" + "=" * 60)
print("  ده نفس الكود الموجود في models.py — class DeepMLPModel")
print("=" * 60)
