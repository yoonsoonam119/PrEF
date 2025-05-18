import  numpy as np
import torch
from collections import OrderedDict
from .utils import y_transform, smart_dim
import torch.functional as F

class Y_Transformer():
    def __init__(self, data):
        ys = []
        for x, y in data:
            ys.append(y)
        ys = torch.cat(ys)
        if isinstance(ys, torch.LongTensor) and torch.all(y >= 0):
            self.type = 'one_hot'
            self.num_classes = torch.max(ys) + 1
        elif isinstance(ys, (torch.FloatTensor, torch.LongTensor, torch.IntTensor)):
            self.type = 'values'
            self.num_classes = ys.shape[1]
        else:
            print(ys)
            assert 0

        #handle mod p task
        if self.num_classes == 99:
            self.num_classes = 97

    def transform(self, y):
        if self.type == 'one_hot':
            return F.one_hot(y, num_classes=self.num_classes).float().detach().numpy()
        elif self.type == 'values':
            y = y.detach().numpy()
            if len(y.shape) == 1:
                return np.expand_dims(y, 1)
            elif len(y.shape) == 2:
                if self.num_classes == 97 and y.shape[-1] == 99:
                    return y[:,:-2]
                else:
                    return y
            else:
                assert 0
        else:
            assert 0



class PrEF_Dump():
    def __init__(self, model, data, save_path, save_name, layer_idx=-1):
        model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.phi = []
        self.ys = []
        self.layer_idx = layer_idx
        yt = Y_Transformer(data)
        x_cat = []
        cur = 0
        tot_size = 0
        for x, y in data:
            x = x.to(self.device)
            arr =model.until_layer(x, layer_idx).to('cpu').detach().flatten(1).numpy()
            x_cat.append(arr)
            tot_size += arr.size
            if tot_size > 1e8:
                print(np.concatenate(x_cat).shape)
                np.save(f"{save_path}/{save_name}_x{str(cur).zfill(3)}", np.concatenate(x_cat))
                cur += 1
                tot_size = 0
                x_cat = []
            self.ys.append(yt.transform(y))
        np.save(f"{save_path}/{save_name}_x{str(cur).zfill(3)}", np.concatenate(x_cat))
        self.ys = np.concatenate(self.ys, axis=0)
        np.save(f"{save_path}/{save_name}_y", self.ys)

class PrEF():
    def __init__(self, model, data, device, n=None, layer_idx=-1):
        model.eval()
        self.model = model.to(device)
        self.phi = []
        self.ys = []
        self.layer_idx = layer_idx
        self.kernel = None
        self.device =device
        self.yt = Y_Transformer(data)
        nc_mats = [ [] for _ in range(self.yt.num_classes)]
        for x, y in data:
            x = x.to(device)
            self.phi.append(model.until_layer(x, self.layer_idx).detach().to('cpu').flatten(1).numpy())
            class_indices = y.argmax(dim=1)  # Convert one-hot to class index
            self.ys.append(self.yt.transform(y))
            for i, val in enumerate(self.phi[-1]):
                cls = class_indices[i].item()
                nc_mats[cls].append(val)
        nc_mats = [np.array(nc_mat) for nc_mat in nc_mats]

        self.ys = np.concatenate(self.ys, axis=0)
        self.phi = np.concatenate(self.phi)

        if n is not None:
            self.ys = self.ys[:n]
            self.phi = self.phi[:n]

        self.label_cnt = self.ys.shape[1]
        self.get_full_eigen()

        self.nc1, self.sigma_w = self.get_nc_measure(nc_mats)
        with torch.no_grad():
            self.p_norm =  sum([torch.sum(torch.pow(p,2)).detach().item() for p in model.parameters()])

    def get_full_eigen(self):
        self.u, self.s, self.v = np.linalg.svd(self.phi,full_matrices=False)
        print('u', self.u.shape)
        print('s', self.s.shape)
        print('v', self.v.shape)

    def train_function(self, smart_mode=True):
        if smart_mode and self.s[-1]/(self.s[0]) < 1e-3:
            self.w_hat = np.linalg.pinv(self.phi.T@self.phi + 1e-8 * np.eye(list(self.v.shape)[1]))@(self.phi.T@self.ys)
        else:
            self.w_hat = self.v.T@(np.diag(np.reciprocal(self.s))@(self.u.T@self.ys))

    def eig_function(self, x=None, v_cnt=None, smart_cut=False):
        if x is None:
            return self.u

        if smart_cut:
            s = self.s / self.s[0]
            for idx, s_ in enumerate(s):
                if s_ < 1e-8:
                    v_cnt = idx
                    break

        if v_cnt is None:
            v_cnt = list(self.v.shape)[1]

        self.model.eval()
        #print(self.model.except_last(x).detach().flatten(1).numpy().shape)
        return self.model.until_layer(x, self.layer_idx).detach().to('cpu').flatten(1).numpy()@(self.v[:v_cnt].T)

    def function(self, x):
        self.model.eval()
        x = self.model.except_last(x).detach().flatten(1).numpy()
        if len(self.w_hat[0]) == 1:
            return x@(self.w_hat[:,0])
        return x@(self.w_hat)

    def project(self, test_loader, device):
        max_layer = self.model.get_layer_cnt()
        self.model.eval()

        model = self.model.to(device)
        test_cnt = 0
        dnn_outs = []
        ys = []
        eig_funcs = []
        feature_matrix = []
        for x, y in test_loader:
            x = x.to(device)
            test_cnt += len(y)
            outs = model(x).to('cpu').detach()
            if len(outs.size()) > 1 and outs.size()[1] == 1:
                outs = outs.flatten()
            dnn_outs.append(outs.numpy())
            feature_matrix.append(model.until_layer(x,-1).flatten(1).to('cpu').detach().numpy())
            y = self.yt.transform(y)
            ys.append(y)
            eig_funcs.append(self.eig_function(x))

        feature_matrix = np.concatenate(feature_matrix)
        base_norm = np.sqrt(test_cnt * self.yt.num_classes)
        ys = np.concatenate(ys).astype('float32')
        y_mean = np.mean(ys)
        ys -= y_mean
        ys /= np.linalg.norm(ys)
        eig_funcs = np.concatenate(eig_funcs) - y_mean  # test_cnt X p
        eig_funcs /= np.linalg.norm(eig_funcs, axis=0)
        dnn_outs = (np.concatenate(dnn_outs) - y_mean) / base_norm
        eig_funcs = smart_dim(eig_funcs)
        dnn_outs = smart_dim(dnn_outs)
        ys = smart_dim(ys)
        print(eig_funcs.shape)
        print(dnn_outs.shape)
        print(ys.shape)
        eig_funcs, r = np.linalg.qr(eig_funcs)
        print(eig_funcs[:, 0])

        true_inners = np.sum(np.power(ys.T @ eig_funcs, 2), axis=0)
        print(true_inners.shape)
        dnn_inners = np.sum(np.power(dnn_outs.T @ eig_funcs, 2), axis=0)
        dnn_norm = np.linalg.norm(dnn_outs)

        true_projection = true_inners
        self_projection = dnn_inners / np.power(dnn_norm, 2)

        print(true_projection.shape)
        print(self_projection.shape)
        print(self.phi.shape)
        d_lr = 1-get_d_lr(feature_matrix, np.copy(dnn_outs))
        return true_projection, self_projection, d_lr, dnn_norm

    def get_kernel(self):
        return self.phi.T @ self.phi

    def get_nc_measure(self, nc_mats):
        class_means = []
        for i, mat in enumerate(nc_mats):
            class_means.append(np.mean(mat,axis=0))
            nc_mats[i] -= class_means[-1]

        global_mean = np.mean(np.array(class_means), axis=0)
        print(global_mean.shape)
        out_class_var = 0
        for class_mean in class_means:
            v = (class_mean - global_mean).flatten()
            out_class_var += np.outer(v,v)
        out_class_var /= len(class_means)
        print(np.trace(out_class_var))
        #in_class_var = 0
        for mat in nc_mats:
            in_class_var = mat.T@mat
            #for vec in mat:
            #    in_class_var += np.outer(vec,vec)
        print(in_class_var.shape)
        in_class_var /= len(nc_mats)*len(nc_mats[0])
        print('nc1:', np.trace(np.linalg.pinv(out_class_var+ 1e-4*np.eye(len(out_class_var)))@in_class_var))
        print('sigma_w:', np.trace(in_class_var))
        print(len(nc_mats)*len(nc_mats[0]))
        print(np.trace(np.linalg.pinv(out_class_var)@in_class_var))
        return np.trace(np.linalg.pinv(out_class_var+ 1e-4*np.eye(len(out_class_var)))@in_class_var).item(), np.trace(in_class_var).item()

    def get_s_init(self, init_kernel):
        if self.kernel is None:
            self.kernel = self.get_kernel()
        if init_kernel is None:
            return 1
        cur_kernel = self.kernel
        center(cur_kernel)
        center(init_kernel)
        top = np.trace(cur_kernel@init_kernel)
        bot = np.linalg.norm(cur_kernel) * np.linalg.norm(init_kernel)
        return (top/bot).item()

def center(mat):
    print(mat.shape)
    mat -= np.ones([1,mat.shape[0]])@mat/(mat.shape[0])

def get_d_lr(mat1,mat2):
    #mat must be nXp or nXc
    center(mat1)
    center(mat2)
    mat2/= np.expand_dims(np.linalg.norm(mat2,axis=0),0)
    u, s, v = np.linalg.svd(mat2, full_matrices=False)
    #remove smallest eigendirection as it if noise (byproduct of centering)
    mat2 = u[:,:-1]
    print(mat1.shape)
    print(mat2.shape)
    print(s)
    top = np.sum(np.power(mat1.T@mat2,2))
    bot = np.linalg.norm(mat1.T@mat1) * np.linalg.norm(mat2.T@mat2)
    return top/bot

