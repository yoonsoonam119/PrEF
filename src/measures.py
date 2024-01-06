import numpy as np
import torch


a = np.random.randn(20,5)
b = np.concatenate([np.eye(5) for _ in range(4)])

print(b.shape)

def center(mat):
    mat -= np.ones([1,mat.shape[0]])@mat/(mat.shape[0])

def cka_from_pref(tps, eigs, label_cnt=10):
    eigs = eigs[1:]
    tps = tps[1:]
    eigs /= np.sqrt(np.sum(np.power(eigs,2)))
    return np.sqrt(label_cnt) * np.sum(tps * eigs)

def cka_from_raw(mat1,mat2):
    #mat must be nXp or nXc
    center(mat1)
    center(mat2)
    top = np.sum(np.power(mat1.T@mat2,2))
    bot = np.linalg.norm(mat1.T@mat1) * np.linalg.norm(mat2.T@mat2)
    return top/bot

def cka(feature_matrix, dnn_out_matrix):
    u, s, v = np.linalg.svd(dnn_out_matrix, full_matrices=False)
    return cka_from_raw(feature_matrix, u)


def nc1_method1(phi, y):
    label_list = []
    label_dict = {}

    for vec, label in zip(phi,y):
        tlabel = tuple(label)
        if tlabel not in label_list:
            label_list.append(tlabel)
            label_dict[tlabel] = []

        label_dict[tlabel].append(vec)

    label_means = []
    ss_w = 0
    global_mean = 0
    label_cnts = []
    for vecs in label_dict.values():
        label_cnt = len(vecs)
        vecs = np.stack(vecs)
        label_mean = np.mean(vecs,axis=0)
        label_cnts.append(label_cnt)
        label_means.append(label_mean)
        diff = vecs - label_mean
        ss_w += diff.T@diff
        global_mean += np.sum(vecs,axis=0)

    tot_n = sum(label_cnts)
    global_mean /= tot_n
    ss_w /= tot_n
    ss_b = 0

    for mean_vec, class_cnt in zip(label_means, label_cnts):
        mean_diff = np.expand_dims(mean_vec - global_mean,1)
        ss_b += class_cnt * np.outer(mean_diff,mean_diff)
    ss_b /= tot_n

    return float(np.trace(ss_w@(ss_b.T)))

def nc1_method2(phi,y):
    label_list = []
    label_dict = {}

    for vec, label in zip(phi,y):
        tlabel = tuple(label)
        if tlabel not in label_list:
            label_list.append(tlabel)
            label_dict[tlabel] = []

        label_dict[tlabel].append(vec)

    label_means = []
    global_mean = 0
    label_cnts = []
    for key, vecs in label_dict.items():
        label_cnt = len(vecs)
        vecs = np.stack(vecs)
        label_mean = np.mean(vecs,axis=0)
        label_cnts.append(label_cnt)
        label_means.append(label_mean)
        label_dict[key] = vecs - label_mean
        global_mean += np.sum(vecs,axis=0)

    tot_n = sum(label_cnts)
    global_mean /= tot_n

    weighted_means = []
    for mean_vec, class_cnt in zip(label_means, label_cnts):
        mean_diff = mean_vec - global_mean
        weighted_means.append(mean_diff * np.sqrt(class_cnt/tot_n))

    ret = 0
    for vec in weighted_means:
        for mat in label_dict.values():
            ret += np.sum(np.power(mat@vec,2))

    return float(ret/tot_n)

mat1 = np.random.randn(5,4)
mat2 = np.random.randn(5,8)
print(cka(mat1,mat1))