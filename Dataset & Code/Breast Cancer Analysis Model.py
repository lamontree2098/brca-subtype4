"""
BRCA 오믹스 데이터 기반
- (집합의 분할) ER/PR/HER2로 임상 아형(Subtype) 라벨 생성
- (그래프 이론 + 인접행렬/고유값) 상관 그래프 → 라플라시안 고유벡터로 스펙트럴 특징 생성
- (포함-배제) 아형별 상위 특징 집합 겹침 출력(정성 분석 단서)

필요 라이브러리: numpy, pandas, matplotlib, scikit-learn
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, f1_score, roc_curve, auc
)
from sklearn.decomposition import PCA
from sklearn.preprocessing import label_binarize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer

# =========================
# (0) 사용자 설정
# =========================

# 제공된 파일 우선순위(환경에 맞게 경로 수정 가능)
CANDIDATE_PATHS = [
    r"/mnt/data/brca_data_w_subtypes.csv",  # 업로드된 파일(현재 대화 환경)
    r"/mnt/data/data.csv",
    "brca_data_w_subtypes.csv",             # 로컬에서 실행 시
    "data.csv"
]

# True면 그래프를 보여줌 / False면 저장 또는 미표시(빈 창 방지용 close 포함)
SHOW_PLOTS = True

# 그래프(상관 네트워크) 간선 생성 임계값(|corr| >= threshold)
CORR_THRESHOLD = 0.60

# 라플라시안 고유벡터로 만들 스펙트럴 특징 차원 수
N_SPECTRAL_COMPONENTS = 25

# 고차원 특징에서 학습에 사용할 상위 특징 수(ANOVA F-score 기반)
TOP_K_FEATURES = 400


# =========================
# (1) 유틸: 안전한 Figure 처리(빈 창 방지)
# =========================
def safe_show_or_close(fig=None):
    """
    - SHOW_PLOTS=True  -> plt.show()
    - SHOW_PLOTS=False -> figure를 닫아 빈 창/불필요 출력 방지
    """
    if SHOW_PLOTS:
        plt.show()
    else:
        if fig is None:
            plt.close("all")
        else:
            plt.close(fig)


# =========================
# (2) 데이터/라벨 관련 함수
# =========================
def pick_existing_path(paths):
    """후보 경로 중 실제 존재하는 파일 경로를 하나 선택"""
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def make_clinical_subtype(er, pr, her2):
    """
    (집합의 분할) ER/PR/HER2 상태(Positive/Negative)를 이용해 4개 임상 아형으로 분할

    HR = (ER or PR)
    - TNBC: HR-, HER2-
    - HR+/HER2-: HR+, HER2-
    - HER2+: HR-, HER2+
    - HR+/HER2+: HR+, HER2+
    """
    hr = (er == "Positive") or (pr == "Positive")
    her2_pos = (her2 == "Positive")

    if (not hr) and (not her2_pos):
        return "TNBC"
    if hr and (not her2_pos):
        return "HR+/HER2-"
    if (not hr) and her2_pos:
        return "HER2+"
    return "HR+/HER2+"


# =========================
# (3) 그래프 스펙트럴 특징(인접행렬/고유값/고유벡터 활용)
# =========================
class GraphSpectralFeatures(BaseEstimator, TransformerMixin):
    """
    (그래프 이론 + 행렬)
    - 특징 간 상관관계로 인접행렬 A 구성
    - 라플라시안 L = D - A
    - L의 고유벡터(작은 고유값 방향)를 이용해 샘플을 투영 → 스펙트럴 특징 생성
    """
    def __init__(self, corr_threshold=0.6, n_components=20, eps=1e-12):
        self.corr_threshold = float(corr_threshold)
        self.n_components = int(n_components)
        self.eps = float(eps)

    def fit(self, X, y=None):
        X = np.asarray(X)

        # (1) 상관계수 행렬 corr 계산
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / max(Xc.shape[0] - 1, 1)

        std = np.sqrt(np.clip(np.diag(cov), a_min=0, a_max=None))
        corr = cov / (std[:, None] * std[None, :] + self.eps)

        # (2) 인접행렬 A 구성: |corr| >= threshold 인 경우 간선
        A = (np.abs(corr) >= self.corr_threshold).astype(float)
        np.fill_diagonal(A, 0.0)

        # (3) 라플라시안 L = D - A
        deg = A.sum(axis=1)
        L = np.diag(deg) - A

        # (4) 고유분해 (대칭행렬 → eigh)
        w, v = np.linalg.eigh(L)
        idx = np.argsort(w)
        w = w[idx]
        v = v[:, idx]

        # (5) 첫 성분(0에 가까운 고유값)은 보통 제외
        start = 1 if v.shape[1] > 1 else 0
        k = min(self.n_components, v.shape[1] - start)

        self.adj_ = A
        self.laplacian_eigvals_ = w
        self.laplacian_eigvecs_ = v[:, start:start + k]
        return self

    def transform(self, X):
        X = np.asarray(X)
        return X @ self.laplacian_eigvecs_


# =========================
# (4) 시각화 함수들 (그래프 텍스트는 영어)
# =========================
def plot_class_distribution(labels, title="Subtype distribution (Set partition result)"):
    vc = pd.Series(labels).value_counts().sort_index()
    fig = plt.figure()
    plt.bar(vc.index, vc.values)
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    safe_show_or_close(fig)


def plot_pca_2d(X, y, class_names, title="PCA (2D) on scaled features"):
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X)

    fig = plt.figure()
    for cls_idx, cls_name in enumerate(class_names):
        mask = (y == cls_idx)
        plt.scatter(Z[mask, 0], Z[mask, 1], label=cls_name, alpha=0.7)

    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    safe_show_or_close(fig)


def plot_conf_mat(y_true, y_pred, class_names, title="Confusion matrix"):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)

    fig, ax = plt.subplots()
    disp.plot(ax=ax, values_format="d")
    ax.set_title(title)
    plt.tight_layout()
    safe_show_or_close(fig)


def plot_roc_multiclass(y_true, y_proba, class_names, title="ROC curves (One-vs-Rest)"):
    y_bin = label_binarize(y_true, classes=np.arange(len(class_names)))

    fig = plt.figure()
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    safe_show_or_close(fig)


def plot_adjacency_and_eigs(adj, eigvals, title_prefix="Feature correlation graph"):
    # Adjacency matrix heatmap
    fig1 = plt.figure()
    plt.imshow(adj, aspect="auto")
    plt.title(f"{title_prefix}: Adjacency matrix")
    plt.xlabel("Feature index")
    plt.ylabel("Feature index")
    plt.tight_layout()
    safe_show_or_close(fig1)

    # Laplacian eigenvalues
    fig2 = plt.figure()
    plt.plot(np.arange(len(eigvals)), eigvals, marker="o")
    plt.title(f"{title_prefix}: Laplacian eigenvalues")
    plt.xlabel("Index")
    plt.ylabel("Eigenvalue")
    plt.tight_layout()
    safe_show_or_close(fig2)


# =========================
# (5) 정성 분석 단서: 계수 기반 상위 특징 + 포함-배제 겹침
# =========================
def qualitative_clues_from_lr(coef, selected_feature_names, class_names, top_n=15):
    """
    로지스틱 회귀 계수로부터 정성적 단서 추출:
    - 각 클래스별로 양의 방향으로 크게 기여하는 특징 top_n개
    """
    clues = {}
    for ci, cname in enumerate(class_names):
        top_idx = np.argsort(coef[ci])[::-1][:top_n]
        top_feats = [(selected_feature_names[j], float(coef[ci, j])) for j in top_idx]
        clues[cname] = top_feats
    return clues


def inclusion_exclusion_demo(clues, top_n=10):
    """
    (포함-배제 원리) 아형별 top_n 특징 집합의 합집합/교집합 정보를 출력
    → “공통적으로 중요한 특징 vs 특정 아형 특이 특징” 정성 분석 단서
    """
    sets = {k: set([f for f, _ in v[:top_n]]) for k, v in clues.items()}
    keys = list(sets.keys())

    union_size = len(set().union(*[sets[k] for k in keys]))

    print("\n[포함-배제 원리 예시] (정성 분석 단서)")
    print(f"- 각 아형별 상위 {top_n}개 특징 집합을 만들었습니다.")
    print(f"- 4개 집합 합집합 크기 |A∪B∪C∪D| = {union_size}")

    # 쌍별 교집합(겹침) 예시
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = sets[keys[i]].intersection(sets[keys[j]])
            if len(inter) > 0:
                example = list(inter)[:5]
                print(f"  • |{keys[i]} ∩ {keys[j]}| = {len(inter)} (예: {example})")


# =========================
# (6) 메인 실행
# =========================
def main():
    # 1) 데이터 로드
    path = pick_existing_path(CANDIDATE_PATHS)
    if path is None:
        raise FileNotFoundError("데이터 파일을 찾지 못했습니다. brca_data_w_subtypes.csv 또는 data.csv 경로를 확인해주세요.")

    print(f"데이터를 불러옵니다: {path}")
    df = pd.read_csv(path)
    print(f"데이터 크기(행, 열): {df.shape}")

    # 2) 라벨 생성(집합의 분할)
    needed = ["ER.Status", "PR.Status", "HER2.Final.Status"]
    for c in needed:
        if c not in df.columns:
            raise ValueError(f"필수 열이 없습니다: {c}")

    # Positive/Negative만 사용(모호/결측 제거)
    df_clean = df[
        df["ER.Status"].isin(["Positive", "Negative"]) &
        df["PR.Status"].isin(["Positive", "Negative"]) &
        df["HER2.Final.Status"].isin(["Positive", "Negative"])
    ].copy()

    print(f"상태값이 명확한 샘플만 사용합니다(Positive/Negative): {len(df_clean)}개 / {len(df)}개")

    df_clean["Subtype"] = df_clean.apply(
        lambda r: make_clinical_subtype(r["ER.Status"], r["PR.Status"], r["HER2.Final.Status"]),
        axis=1
    )

    print("\n[집합의 분할 결과] (서로소 아형 집합)")
    print(df_clean["Subtype"].value_counts())

    # 3) 특징/라벨 구성
    X_df = df_clean.select_dtypes(include=[np.number]).copy()
    y_raw = df_clean["Subtype"].astype(str).values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = list(le.classes_)

    print("\n학습 라벨(아형) 목록:", class_names)
    print("수치형 특징 수:", X_df.shape[1])

    # 4) 학습/평가 분할(층화)
    X_train, X_test, y_train, y_test = train_test_split(
        X_df.values, y, test_size=0.2, random_state=42, stratify=y
    )
    print("\n학습/평가 데이터 분할 완료(층화 분할).")
    print("Train:", X_train.shape, "Test:", X_test.shape)

    # 5) 모델1: 기본(SelectKBest + StandardScaler + Multinomial LR)
    baseline = Pipeline([
        ("select", SelectKBest(f_classif, k=min(TOP_K_FEATURES, X_train.shape[1]))),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=3000,
            multi_class="multinomial",
            class_weight="balanced"
        ))
    ])

    print("\n[모델1] 기본 모델을 학습합니다...")
    baseline.fit(X_train, y_train)
    pred1 = baseline.predict(X_test)

    acc1 = accuracy_score(y_test, pred1)
    f1m1 = f1_score(y_test, pred1, average="macro")
    print(f"모델1 성능: Accuracy={acc1:.3f}, Macro-F1={f1m1:.3f}")
    print("\n분류 리포트(모델1):")
    print(classification_report(y_test, pred1, target_names=class_names))

    # 6) 모델2: 그래프 스펙트럴 특징 추가(그림 개념 반영)
    graph_model = Pipeline([
        ("select", SelectKBest(f_classif, k=min(TOP_K_FEATURES, X_train.shape[1]))),
        ("scaler", StandardScaler()),
        ("union", FeatureUnion([
            ("orig", FunctionTransformer(lambda X: X, feature_names_out="one-to-one")),
            ("spec", GraphSpectralFeatures(
                corr_threshold=CORR_THRESHOLD,
                n_components=N_SPECTRAL_COMPONENTS
            ))
        ])),
        ("clf", LogisticRegression(
            max_iter=3000,
            multi_class="multinomial",
            class_weight="balanced"
        ))
    ])

    print("\n[모델2] 그래프 스펙트럴 특징을 추가한 모델을 학습합니다...")
    graph_model.fit(X_train, y_train)
    pred2 = graph_model.predict(X_test)

    acc2 = accuracy_score(y_test, pred2)
    f1m2 = f1_score(y_test, pred2, average="macro")
    print(f"모델2 성능: Accuracy={acc2:.3f}, Macro-F1={f1m2:.3f}")
    print("\n분류 리포트(모델2):")
    print(classification_report(y_test, pred2, target_names=class_names))

    # 7) 최종 선택(성능이 더 좋은 쪽)
    best_model = graph_model if f1m2 >= f1m1 else baseline
    best_name_en = "Graph model" if best_model is graph_model else "Baseline model"
    print(f"\n최종 선택 모델: {('모델2(그래프)' if best_model is graph_model else '모델1(기본)')}")

    # 8) 시각화(정성 분석 단서용)
    plot_class_distribution(y_raw, title="Subtype distribution (Set partition result)")

    X_scaled_all = StandardScaler().fit_transform(X_df.values)
    plot_pca_2d(X_scaled_all, y, class_names, title="PCA (2D) on scaled features")

    y_pred_best = best_model.predict(X_test)
    plot_conf_mat(y_test, y_pred_best, class_names, title=f"Confusion matrix ({best_name_en})")

    y_proba = best_model.predict_proba(X_test)
    plot_roc_multiclass(y_test, y_proba, class_names, title=f"ROC curves ({best_name_en})")

    # 그래프 모델이면 인접행렬/고유값 스펙트럼도 출력
    if best_model is graph_model:
        spec_step = best_model.named_steps["union"].transformer_list[1][1]  # ('spec', GraphSpectralFeatures)
        plot_adjacency_and_eigs(
            spec_step.adj_,
            spec_step.laplacian_eigvals_,
            title_prefix="Feature correlation graph"
        )

    # 9) 정성 분석 단서: 계수 기반 상위 특징 + 포함-배제 겹침
    selector = best_model.named_steps["select"]
    selected_idx = selector.get_support(indices=True)
    selected_feature_names = X_df.columns[selected_idx].tolist()
    n_orig = len(selected_feature_names)

    lr = best_model.named_steps["clf"]

    # graph_model은 (orig + spec)로 특징이 합쳐졌으므로 orig 부분 계수만 사용
    if best_model is graph_model:
        coef_orig = lr.coef_[:, :n_orig]
    else:
        coef_orig = lr.coef_

    clues = qualitative_clues_from_lr(coef_orig, selected_feature_names, class_names, top_n=15)

    print("\n[정성 분석 단서] 아형별 상위 기여 특징(원본 특징 계수 기반) 일부:")
    for cname in class_names:
        print(f"\n- {cname}:")
        for feat, w in clues[cname][:8]:
            print(f"  {feat:30s}  weight={w:+.4f}")

    inclusion_exclusion_demo(clues, top_n=10)

    print("\n완료되었습니다.")


if __name__ == "__main__":
    main()
