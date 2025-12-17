import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, accuracy_score, roc_curve
import matplotlib.pyplot as plt


def make_auc_aupr_picture(yt, yp):
    precision, recall, _, = precision_recall_curve(yt, yp)
    aupr = -np.trapz(precision, recall)
    fpr, tpr, _ = roc_curve(yt, yp)
    auc = roc_auc_score(yt, yp)
    plt.figure()
    plt.plot(fpr, tpr, color='red', lw=2, label='AUC:%0.4f' % auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')

    plt.grid()  # 在图中添加网格
    plt.legend(loc='lower right')
    plt.title('ROC curve')
    plt.show()

    plt.figure()
    plt.plot(recall, precision, color='green', lw=2, label='AUPR:%0.4f' % aupr)
    plt.xlim([0, 1])
    plt.ylim([0, 1.02])
    plt.plot([1, 0], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('Recall')
    plt.ylabel('Precision')

    plt.grid()  # 在图中添加网格
    plt.legend(loc=0)
    plt.title('PR curve')
    plt.show()

    real_score = np.mat(yt)
    predict_score = np.mat(yp)
    sorted_predict_score = np.array(sorted(list(set(np.array(predict_score).flatten()))))
    sorted_predict_score_num = len(sorted_predict_score)
    thresholds = sorted_predict_score[np.int32(sorted_predict_score_num * np.arange(1, 1000) / 1000)]
    thresholds = np.mat(thresholds)
    thresholds_num = thresholds.shape[1]
    predict_score_matrix = np.tile(predict_score, (thresholds_num, 1))
    negative_index = np.where(predict_score_matrix < thresholds.T)
    positive_index = np.where(predict_score_matrix >= thresholds.T)
    predict_score_matrix[negative_index] = 0
    predict_score_matrix[positive_index] = 1
    TP = predict_score_matrix.dot(real_score.T)
    FP = predict_score_matrix.sum(axis=1) - TP
    FN = real_score.sum() - TP
    TN = len(real_score.T) - TP - FP - FN
    tpr = TP / (TP + FN)
    recall_list = tpr
    precision_list = TP / (TP + FP)
    f1_score_list = 2 * TP / (len(real_score.T) + TP - TN)
    accuracy_list = (TP + TN) / len(real_score.T)
    specificity_list = TN / (TN + FP)
    max_index = np.argmax(f1_score_list)
    f1_score = f1_score_list[max_index]
    accuracy = accuracy_list[max_index]
    print("f1_score: {}, acc: {}".format(f1_score, accuracy))


def calculate_median(yt, yp):
    auc = roc_auc_score(yt, yp)
    fpr, tpr, _ = roc_curve(yt, yp)
    precision, recall, _, = precision_recall_curve(yt, yp)
    aupr = -np.trapz(precision, recall)
    return auc, fpr, tpr, aupr, precision, recall


# yp_p_1 = np.load('y_pred_balance_0.npy')
# yt_p_1 = np.load('y_true_balance_0.npy')
#
# yp_p_2 = np.load('y_pred_p=2_0.npy')
# yt_p_2 = np.load('y_true_p=2_0.npy')
#
# yp_p_3 = np.load('y_pred_p=3_0.npy')
# yt_p_3 = np.load('y_true_p=3_0.npy')
#
# yp_p_5 = np.load('y_pred_p=5_0.npy')
# yt_p_5 = np.load('y_true_p=5_0.npy')
#
# yp_all = np.load('../../logs/y_pred_reduce_1000.npy')
# yt_all = np.load('../../logs/y_true_reduce_1000.npy')
#
# plt.figure()
# plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
# plt.xlim([0, 1])
# plt.ylim([0, 1])
# plt.xlabel('False Positive Rate')
# plt.ylabel('True Positive Rate')
# plt.grid()  # 在图中添加网格

#
# auc, fpr, tpr, _, _, _ = calculate_median(yt_p_1, yp_p_1)
# plt.plot(fpr, tpr, color='red', lw=2, label='p=1 AUC:%0.4f' % auc)
#
# auc, fpr, tpr, _, _, _ = calculate_median(yt_p_2, yp_p_2)
# plt.plot(fpr, tpr, color='springgreen', lw=2, label='p=2 AUC:%0.4f' % auc)
#
# auc, fpr, tpr, _, _, _ = calculate_median(yt_p_3, yp_p_3)
# plt.plot(fpr, tpr, color='orange', lw=2, label='p=3 AUC:%0.4f' % auc)
#
# auc, fpr, tpr, _, _, _ = calculate_median(yt_p_5, yp_p_5)
# plt.plot(fpr, tpr, color='deepskyblue', lw=2, label='p=5 AUC:%0.4f' % auc)
#
# auc, fpr, tpr, _, _, _ = calculate_median(yt_all, yp_all)
# plt.plot(fpr, tpr, color='blueviolet', lw=2, label='all AUC:%0.4f' % auc)
# plt.legend(loc='lower right')
#
# plt.title('ROC curve')
# plt.show()


# plt.figure()
#
# plt.xlim([0, 1])
# plt.ylim([0, 1.02])
# plt.plot([1, 0], [0, 1], color='navy', lw=2, linestyle='--')
# plt.xlabel('Recall')
# plt.ylabel('Precision')
# plt.grid()  # 在图中添加网格
#
# _, _, _, aupr, precision, recall = calculate_median(yt_p_1, yp_p_1)
# plt.plot(recall, precision, color='red', lw=2, label='p=1 AUPR:%0.4f' % aupr)
#
# _, _, _, aupr, precision, recall = calculate_median(yt_p_2, yp_p_2)
# plt.plot(recall, precision, color='springgreen', lw=2, label='p=2 AUPR:%0.4f' % aupr)
#
# _, _, _, aupr, precision, recall = calculate_median(yt_p_3, yp_p_3)
# plt.plot(recall, precision, color='orange', lw=2, label='p=3 AUPR:%0.4f' % aupr)
#
# _, _, _, aupr, precision, recall = calculate_median(yt_p_5, yp_p_5)
# plt.plot(recall, precision, color='deepskyblue', lw=2, label='p=5 AUPR:%0.4f' % aupr)
#
# _, _, _, aupr, precision, recall = calculate_median(yt_all, yp_all)
# aupr = 0.5487
# plt.plot(recall, precision, color='blueviolet', lw=2, label='all  AUPR:%0.4f' % aupr)
#
# plt.legend(loc=0)
# plt.title('PR curve')
# plt.show()
yp = np.load('y_pred_ccle_1_0.npy')
yt = np.load('y_true_ccle_1_0.npy')
make_auc_aupr_picture(yt, yp)

