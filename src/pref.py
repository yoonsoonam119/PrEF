class Kernel_Machine_Last_Dump():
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

class Kernel_Machine_Intermediate():
    def __init__(self, model, data, layer_idx=-1):
        model.eval()
        self.model = model
        self.phi = []
        self.ys = []
        self.layer_idx = layer_idx
        yt = Y_Transformer(data)
        for x, y in data:
            self.phi.append(model.until_layer(x, self.layer_idx).detach().flatten(1).numpy())
            self.ys.append(yt.transform(y))

        self.ys = np.concatenate(self.ys, axis=0)
        self.phi = np.concatenate(np.array(self.phi),axis=0)

        self.get_full_eigen()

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

    def eig_function(self, x=None, v_cnt=None, smart_cut=True):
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
        return self.model.except_last(x).detach().flatten(1).numpy()@(self.v[:v_cnt].T)
        '''
        eig_funcs = np.concatenate(eig_funcs)
        print(eig_funcs)
        eig_funcs /= np.linalg.norm(eig_funcs,axis=0)
        return eig_funcs
        '''
    def function(self, x):
        self.model.eval()
        x = self.model.except_last(x).detach().flatten(1).numpy()
        if len(self.w_hat[0]) == 1:
            return x@(self.w_hat[:,0])
        return x@(self.w_hat)