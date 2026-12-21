"""Build the train-only practical notebook; --execute saves verified cell outputs."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
PATH = ROOT / "notebooks" / "06_thuc_hanh_nhanh.ipynb"


def build():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [md("""# Thực hành nhanh: dữ liệu → đổi Pipeline → CV → tìm siêu tham số

Chỉ dùng tập **train**, lấy khoảng 2.000 dòng theo nguyên nhóm xe, seed 42.
Đây là bài thực hành với 3 fold, **không phải kết quả báo cáo chính**.
Không đọc tập test và không thay cấu hình đóng băng.

Chọn kernel `.venv`. Lần đầu chạy toàn bộ; khi vấn đáp chỉ sửa và chạy ô tương ứng.
Mã hỗ trợ: `src/practice.py`. Các kết quả minh họa chỉ lưu trong `reports/practice/`.
"""), code("""import sys, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.model_selection import GridSearchCV, GroupKFold
from threadpoolctl import threadpool_limits
from src.practice import FEATURES, OUTPUT, load_sample, make_estimator, group_folds, evaluate, summarise

START = time.perf_counter()
N_ROWS = 2000      # Có thể tăng sau buổi báo cáo; ưu tiên thời gian chạy ngắn.
N_SPLITS = 3
dev = load_sample(N_ROWS)
X, y, groups = dev[FEATURES], dev['price'], dev['group_id']
OUTPUT.mkdir(parents=True, exist_ok=True)
pd.set_option('display.max_columns', 20, 'display.float_format', '{:,.2f}'.format)
print('Python:', sys.executable)
print('Số dòng:', len(dev), '| Số nhóm xe:', groups.nunique(), '| Số đặc trưng:', len(FEATURES))
display(dev[['brand', 'model', 'mileage_km', 'power_kw', 'price']].head())
"""), md("""## 1. Thống kê lại một cột và vẽ phân bố — Bài 1

Đổi `COLUMN` thành `power_kw`, `engine_cc` hoặc `production_year` rồi chạy lại ô này.
Đây là số liệu trên tập con thực hành. NaN của dữ liệu sạch sẽ được điền **trong từng fold**.
"""), code("""COLUMN = 'mileage_km'
display(dev[COLUMN].describe().to_frame('giá trị'))
missing = dev[FEATURES].isna().sum().rename('n_missing').to_frame()
missing['missing_pct'] = missing['n_missing'] / len(dev) * 100
display(missing.sort_values('n_missing', ascending=False).head(8))
ax = dev[COLUMN].dropna().hist(bins=35, figsize=(8, 3))
ax.set(title=f'Phân bố {COLUMN} trên tập train thực hành', xlabel=COLUMN, ylabel='Số tin')
plt.tight_layout(); plt.show()
"""), md("""## 2. Kiểm tra việc chia nhóm — Bài 1 và Bài 2

Mỗi dòng được làm validation đúng một lần; cùng nhóm xe không nằm ở cả hai phía.
"""), code("""folds = group_folds(dev, N_SPLITS)
display(pd.DataFrame([
    {'fold': k, 'n_train': len(tr), 'n_valid': len(va),
     'group_overlap': len(set(groups.iloc[tr]) & set(groups.iloc[va]))}
    for k, (tr, va) in enumerate(folds)
]))
assert all(set(groups.iloc[tr]).isdisjoint(groups.iloc[va]) for tr, va in folds)
"""), md("""## 3. Chạy mô hình và đọc các chỉ số — Bài 2

Các mô hình dùng tham số mặc định của dự án, One-hot + Standard, giá gốc.
Đây là kiểm tra chạy được, không phải so sánh với các mô hình đã tinh chỉnh trong báo cáo.
Có thể sửa `MODELS` để thêm/bớt thuật toán; `baseline` đoán trung vị của phần train trong mỗi fold.
"""), code("""MODELS = ['baseline', 'ridge', 'knn', 'svr', 'rf', 'hgb']
all_scores, all_oof = [], []
for model in MODELS:
    scores, pred = evaluate(dev, model, n_splits=N_SPLITS)
    all_scores.append(scores); all_oof.append(pred)
    print(model, 'OK')
scores = pd.concat(all_scores, ignore_index=True)
oof = pd.concat(all_oof, ignore_index=True)
summary = summarise(scores)
summary.to_csv(OUTPUT / 'notebook_models_summary.csv', index=False)
display(summary)
"""), md("""**Cách đọc:** MAE/RMSE tính bằng EUR, thấp hơn tốt hơn; R² cao hơn tốt hơn;
MedAPE tính bằng %. Cần đọc cả MAE validation và độ lệch chuẩn.
KNN trọng số khoảng cách có MAE train gần 0 vì một điểm là láng giềng của chính nó;
không dùng riêng số đó để kết luận chất lượng tổng quát.

## 4. Đổi phương pháp điền khuyết — Bài 1 và Bài 2

Chỉ thay cách điền biến số; giữ nguyên dữ liệu, mô hình và fold.
"""), code("""imputation_scores = []
for strategy in ['median', 'mean']:
    one, _ = evaluate(dev, 'ridge', n_splits=N_SPLITS, imputer=strategy)
    imputation_scores.append(one.assign(model=f'ridge_imputer_{strategy}'))
display(summarise(pd.concat(imputation_scores, ignore_index=True)))
"""), md("""## 5. Đổi siêu tham số hoặc thay thuật toán — Bài 2

Đổi `PARAMS`. Nếu đổi `MODEL`, sửa tên tham số cho phù hợp: `ridge/alpha`,
`knn/n_neighbors`, `svr/C`, `rf/min_samples_leaf`, `hgb/max_iter`.
Chạy ô này độc lập với ô so sánh các mô hình.
"""), code("""MODEL = 'ridge'
PARAMS = {'alpha': 10.0}
LOG_TARGET = True
changed_scores, changed_oof = evaluate(dev, MODEL, n_splits=N_SPLITS,
                                      params=PARAMS, log_target=LOG_TARGET)
display(summarise(changed_scores))
# Ví dụ thêm một chỉ số từ dự đoán ngoài fold: trung vị sai số tuyệt đối (EUR).
median_absolute_error = (changed_oof['prediction'] - changed_oof['price']).abs().median()
print('Median absolute error OOF (EUR):', round(median_absolute_error, 2))
"""), md("""## 6. Kiểm tra ảnh hưởng scaling — Bài 2 và Bài 3

Chỉ đổi scaler của KNN, giữ nguyên các điều kiện còn lại.
"""), code("""scaling_scores = []
for scaler in ['none', 'standard']:
    one, _ = evaluate(dev, 'knn', n_splits=N_SPLITS, scaler=scaler)
    scaling_scores.append(one.assign(model=f'knn_scaler_{scaler}'))
display(summarise(pd.concat(scaling_scores, ignore_index=True)))
"""), md("""## 7. Tìm siêu tham số nhỏ và vẽ đường cong kiểm định — Bài 3

Sửa danh sách `ALPHAS`, chạy lại và đọc MAE CV. Mỗi ứng viên được fit Pipeline
riêng trên từng fold. Chỉ dùng GroupKFold trên train, không dùng test.
MAE nhỏ nhất trong cùng lưới là **điểm lựa chọn**, không phải đánh giá độc lập.
[Tham khảo GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html).
"""), code("""ALPHAS = [0.1, 1.0, 10.0]
search = GridSearchCV(
    make_estimator('ridge', log_target=True),
    {'regressor__m__alpha': ALPHAS},
    scoring='neg_mean_absolute_error', cv=GroupKFold(N_SPLITS),
    n_jobs=1, error_score='raise', return_train_score=True,
)
with threadpool_limits(limits=1):
    search.fit(X, y, groups=groups)
results = pd.DataFrame(search.cv_results_)
curve = pd.DataFrame({
    'alpha': results['param_regressor__m__alpha'].astype(float),
    'mae_train': -results['mean_train_score'],
    'mae_valid': -results['mean_test_score'],
    'std_valid': results['std_test_score'],
}).sort_values('alpha')
display(curve)
print('Tốt nhất trong lưới thực hành:', search.best_params_)
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(curve['alpha'], curve['mae_train'], marker='o', label='Train')
ax.errorbar(curve['alpha'], curve['mae_valid'], yerr=curve['std_valid'], marker='o', capsize=3, label='Validation ± std')
ax.set(xscale='log', xlabel='Ridge alpha', ylabel='MAE (EUR)', title='Đường cong kiểm định — tập train thực hành')
ax.legend(); plt.tight_layout(); plt.show()
"""), md("""## 8. Vẽ phần dư và tìm các mẫu sai nhiều — Bài 2

Biểu đồ dùng dự đoán ngoài fold của ô 5. Phần dư = dự đoán − thực tế;
âm nghĩa là dự đoán thấp. Các điểm cực lớn có thể chi phối RMSE.
"""), code("""fig, ax = plt.subplots(figsize=(8, 3))
ax.scatter(changed_oof['prediction'], changed_oof['residual'], s=8, alpha=.35)
ax.axhline(0, color='black', lw=1)
ax.set(xlabel='Giá dự đoán OOF (EUR)', ylabel='Phần dư (EUR)', title=f'Phần dư {MODEL} — tập train thực hành')
plt.tight_layout(); plt.show()
worst = changed_oof.assign(abs_error=changed_oof['residual'].abs()).nlargest(5, 'abs_error')
display(worst)
print('Tổng thời gian chạy notebook (giây):', round(time.perf_counter() - START, 1))
"""), md("""## Kết thúc thực hành

- Mỗi thao tác chỉ cần sửa một ô; không cần chạy lại toàn bộ dự án.
- Các kết quả nhỏ ở đây không thay thế báo cáo chính và không dùng để chọn lại mô hình đã đóng băng.
- Muốn thử nhanh từ terminal: `python -m src.practice --rows 2000 --folds 3`.
- Kết quả kiểm tra mô hình từ terminal: `reports/practice/smoke_summary.csv`.
""")]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = dict(name="python3", display_name="Python (.venv)", language="python")
    return nb


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    nb = build()
    if args.execute:
        from jupyter_client import KernelManager
        from nbclient import NotebookClient
        runtime_root = ROOT / ".viewer-test-tmp"
        runtime_root.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="practice-kernel-", dir=runtime_root) as runtime:
            manager = KernelManager(kernel_name="python3", connection_file=str(Path(runtime) / "connection.json"))
            manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
            env = {**os.environ, "IPYTHONDIR": str(Path(runtime) / "ipython"),
                   "JUPYTER_RUNTIME_DIR": str(Path(runtime) / "jupyter")}
            NotebookClient(nb, km=manager, timeout=180,
                           resources={"metadata": {"path": str(ROOT)}}).execute(env=env)
    nbf.write(nb, PATH)
    print("Wrote", PATH, "| executed:", args.execute)


if __name__ == "__main__":
    main()
