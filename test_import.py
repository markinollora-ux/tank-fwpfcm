# -*- coding: utf-8 -*-
import sys, os, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from run_comparison import (
    FCMBaseline, PFCMBaseline, FWFCMBaseline, FWPFCMBaseline,
    hungarian_accuracy, run_get_fwpfcm_fgs
)
from data_loader import DataLoader
from sklearn.cluster import KMeans

# Load Iris
loader = DataLoader(data_dir='data')
X, y = loader.load_iris(normalize=True)
loader.data = X; loader.labels = y
Xtr, Xte, ytr, yte = loader.split_train_test(test_ratio=0.3, random_state=42)
nc = 3

print("Testing all methods on Iris (single run)...")

# KMeans
km = KMeans(n_clusters=nc, random_state=42, n_init=10)
km.fit(Xtr); p = km.predict(Xte)
print(f"  KMeans:   ACC={hungarian_accuracy(yte,p):.4f}")

# FCM
fcm = FCMBaseline(n_clusters=nc, random_state=42)
fcm.fit(Xtr); p = fcm.predict(Xte)
print(f"  FCM:      ACC={hungarian_accuracy(yte,p):.4f}")

# PFCM
pfcm = PFCMBaseline(n_clusters=nc, random_state=42)
pfcm.fit(Xtr); p = pfcm.predict(Xte)
print(f"  PFCM:     ACC={hungarian_accuracy(yte,p):.4f}")

# FWFCM
fwfcm = FWFCMBaseline(n_clusters=nc, random_state=42)
fwfcm.fit(Xtr); p = fwfcm.predict(Xte)
print(f"  FWFCM:    ACC={hungarian_accuracy(yte,p):.4f}")

# FWPFCM
fwpfcm = FWPFCMBaseline(n_clusters=nc, random_state=42)
fwpfcm.fit(Xtr); p = fwpfcm.predict(Xte)
print(f"  FWPFCM:   ACC={hungarian_accuracy(yte,p):.4f}")

# GET-FWPFCM-FGS
acc, ari, nmi = run_get_fwpfcm_fgs(Xtr, Xte, ytr, yte, nc, 42, 'Iris')
print(f"  GET-FWPFCM-FGS: ACC={acc:.4f} ARI={ari:.4f} NMI={nmi:.4f}")

print("\nAll methods OK!")
