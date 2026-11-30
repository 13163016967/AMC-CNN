import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import os, time

# ---------- 配置 ----------
EPOCHS = 80
BATCH_SIZE = 2048
LEARNING_RATE = 5e-4
DESKTOP = os.path.expanduser("~/Desktop")
MODEL_SAVE_PATH = os.path.join(DESKTOP, "amc_model.h5")
LOG_PATH = os.path.join(DESKTOP, "training_log.txt")

# ---------- 生成带结构特征的仿真数据 ----------
np.random.seed(42)
n_per_class = 8000           # 每类 8000 个样本
n_classes = 11
n_samples = n_per_class * n_classes
seq_len = 128

X_list = []
Y_list = []

for cls in range(n_classes):
    for _ in range(n_per_class):
        # 基础噪声
        iq = np.random.randn(seq_len, 2).astype(np.float32) * 0.5
        
        # 根据类别添加不同的结构特征
        if cls == 0:   # 8PSK-like: 相位调制
            phase = np.random.choice([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi, 5*np.pi/4, 3*np.pi/2, 7*np.pi/4])
            iq[:, 0] += np.cos(phase)
            iq[:, 1] += np.sin(phase)
        elif cls == 1: # AM-DSB-like: 低频幅度调制
            t = np.linspace(0, 2*np.pi, seq_len)
            env = 0.5 + 0.5*np.sin(t)
            iq[:, 0] += env * np.cos(0.3*t)
            iq[:, 1] += env * np.sin(0.3*t)
        elif cls == 2: # AM-SSB-like: 单边带
            t = np.linspace(0, 2*np.pi, seq_len)
            iq[:, 0] += 0.8*np.cos(0.5*t)
            iq[:, 1] += 0.8*np.sin(0.5*t)
        elif cls == 3: # BPSK-like: 二相键控
            bit = np.random.choice([-1, 1])
            iq[:, 0] += bit
            iq[:, 1] += 0
        elif cls == 4: # CPFSK-like: 连续相位频移
            freq = np.random.uniform(0.1, 0.4)
            t = np.linspace(0, 2*np.pi*freq*seq_len, seq_len)
            iq[:, 0] += np.cos(t)
            iq[:, 1] += np.sin(t)
        elif cls == 5: # GFSK-like: 高斯频移
            freq = np.random.uniform(0.05, 0.2)
            t = np.linspace(0, 2*np.pi*freq*seq_len, seq_len)
            iq[:, 0] += np.cos(t)
            iq[:, 1] += np.sin(t)
        elif cls == 6: # PAM4-like: 四电平脉冲
            amp = np.random.choice([-3, -1, 1, 3])
            iq[:, 0] += amp * 0.5
            iq[:, 1] += 0
        elif cls == 7: # QAM16-like: 16点星座
            sym_i = np.random.choice([-3, -1, 1, 3])
            sym_q = np.random.choice([-3, -1, 1, 3])
            iq[:, 0] += sym_i * 0.3
            iq[:, 1] += sym_q * 0.3
        elif cls == 8: # QAM64-like: 64点星座
            sym_i = np.random.choice([-7, -5, -3, -1, 1, 3, 5, 7])
            sym_q = np.random.choice([-7, -5, -3, -1, 1, 3, 5, 7])
            iq[:, 0] += sym_i * 0.15
            iq[:, 1] += sym_q * 0.15
        elif cls == 9: # QPSK-like: 四相键控
            phase = np.random.choice([np.pi/4, 3*np.pi/4, 5*np.pi/4, 7*np.pi/4])
            iq[:, 0] += np.cos(phase)
            iq[:, 1] += np.sin(phase)
        elif cls == 10: # WBFM-like: 宽带调频
            t = np.linspace(0, 4*np.pi, seq_len)
            mod = np.sin(t) + 0.5*np.sin(2*t)
            iq[:, 0] += np.cos(mod)
            iq[:, 1] += np.sin(mod)
        
        X_list.append(iq)
        Y_list.append(cls)

X = np.stack(X_list)
Y = np.array(Y_list)

# 划分训练/测试
idx = np.random.RandomState(42).permutation(len(Y))
split = int(0.7 * len(idx))
train_idx, test_idx = idx[:split], idx[split:]
X_train, X_test = X[train_idx], X[test_idx]
Y_train, Y_test = Y[train_idx], Y[test_idx]

mod_types = ['8PSK','AM-DSB','AM-SSB','BPSK','CPFSK',
             'GFSK','PAM4','QAM16','QAM64','QPSK','WBFM']

print(f"训练样本: {X_train.shape[0]}, 测试样本: {X_test.shape[0]}")

# ---------- 构建模型 ----------
model = models.Sequential([
    layers.Input(shape=(128, 2)),
    layers.Reshape((128, 2, 1)),
    layers.Conv2D(256, (3, 2), activation='relu', padding='same'),
    layers.Dropout(0.25),
    layers.Conv2D(256, (3, 2), activation='relu', padding='same'),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(n_classes, activation='softmax')
])

optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
model.compile(loss='sparse_categorical_crossentropy',
              optimizer=optimizer,
              metrics=['accuracy'])
model.summary()

# ---------- 回调 ----------
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                        patience=5, min_lr=1e-6, verbose=1)
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=15,
                                     restore_best_weights=True, verbose=1)

# ---------- 训练 ----------
start_time = time.time()
history = model.fit(
    X_train, Y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    callbacks=[reduce_lr, early_stop],
    verbose=1
)
train_time = time.time() - start_time
print(f"训练耗时: {train_time:.1f}s")

# ---------- 保存模型 ----------
model.save(MODEL_SAVE_PATH)
print(f"模型已保存至 {MODEL_SAVE_PATH}")

# ---------- 评估 ----------
Y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
acc = accuracy_score(Y_test, Y_pred)
print(f"测试准确率: {acc:.4f}")

# ---------- 绘制训练曲线 ----------
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss')

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy')
plt.tight_layout()
plt.savefig(os.path.join(DESKTOP, 'training_curve.png'), dpi=150)
print("已保存 training_curve.png")

# ---------- 混淆矩阵 ----------
cm = confusion_matrix(Y_test, Y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=mod_types, yticklabels=mod_types)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig(os.path.join(DESKTOP, 'confusion_matrix.png'), dpi=150)
print("已保存 confusion_matrix.png")

# ---------- 模拟 SNR 标签（仿真数据没有真实 SNR，这里用随机值演示） ----------
Z_test = np.random.randint(-20, 22, len(Y_test))  # 模拟 SNR
unique_snrs = np.sort(np.unique(Z_test))
snr_acc = []
for snr in unique_snrs:
    idx_snr = np.where(Z_test == snr)[0]
    if len(idx_snr) > 0:
        acc_snr = accuracy_score(Y_test[idx_snr], Y_pred[idx_snr])
        snr_acc.append(acc_snr)
    else:
        snr_acc.append(0)

plt.figure(figsize=(8,5))
plt.plot(unique_snrs, snr_acc, 'o-')
plt.xlabel('SNR (dB)')
plt.ylabel('Accuracy')
plt.title('Overall Accuracy vs SNR (Simulated)')
plt.grid(True)
plt.savefig(os.path.join(DESKTOP, 'snr_vs_accuracy.png'), dpi=150)
print("已保存 snr_vs_accuracy.png")

# ---------- 各调制类型在不同 SNR 下的准确率 ----------
plt.figure(figsize=(14,8))
for mod_idx, mod_name in enumerate(mod_types):
    per_mod_acc = []
    for snr in unique_snrs:
        mask = (Y_test == mod_idx) & (Z_test == snr)
        if np.sum(mask) > 0:
            acc_m = accuracy_score(Y_test[mask], Y_pred[mask])
        else:
            acc_m = 0
        per_mod_acc.append(acc_m)
    plt.plot(unique_snrs, per_mod_acc, '-o', label=mod_name, linewidth=1.5)

plt.xlabel('SNR (dB)')
plt.ylabel('Accuracy')
plt.title('Per-Modulation Accuracy vs SNR (Simulated)')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(DESKTOP, 'per_mod_snr.png'), dpi=150)
print("已保存 per_mod_snr.png")

# ---------- 保存训练日志 ----------
with open(LOG_PATH, 'w') as f:
    f.write(f"Training Time: {train_time:.1f}s\n")
    f.write(f"Test Accuracy: {acc:.4f}\n")
    f.write(f"Epochs trained: {len(history.history['loss'])}\n")
    f.write(f"Final Train Loss: {history.history['loss'][-1]:.4f}\n")
    f.write(f"Final Val Loss: {history.history['val_loss'][-1]:.4f}\n")
    f.write(f"Final Train Acc: {history.history['accuracy'][-1]:.4f}\n")
    f.write(f"Final Val Acc: {history.history['val_accuracy'][-1]:.4f}\n")
print(f"训练日志已保存至 {LOG_PATH}")

print("\n全部完成！请在桌面上查看生成的图片和模型。")