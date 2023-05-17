import torch
import torch.nn as nn
import numpy as np
from datetime import datetime
import copy
from .loss import MSE_Loss

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pt'
            trace_func (function): trace print function.
                            Default: print
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
        self.model_temp = None

    def __call__(self, val_loss, model):

        #if val_loss > 0:
        score = -val_loss
        #else:
        #    score = val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            if self.model_temp is None:
                self.model_temp = model
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}. Loss: {val_loss}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0
            self.model_temp = copy.deepcopy(model)

    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        #torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

class Stat():
    def __init__(self, name, epoch=None, criterion=nn.NLLLoss()):
        self.name = name
        self.acc = 0.0
        self.loss = 0.0
        self.cnt = 0
        self.epoch = epoch
        self.criterion = criterion

    def add(self, logit, loss, y):
        if isinstance(self.criterion, nn.NLLLoss):
            self.acc += (torch.topk(logit, 1)[1].flatten() == y.flatten()).sum().item()
            self.cnt += y.size()[0]
            self.loss += loss.item() * y.size()[0]
        elif isinstance(self.criterion, nn.MSELoss):
            self.acc += (torch.topk(logit, 1)[1].flatten() == torch.topk(y,1)[1].flatten()).sum().item()
            self.cnt += y.size()[0]
            self.loss += loss.item() * y.size()[0]
        else:
            if isinstance(self.criterion, MSE_Loss):
                self.acc += (torch.topk(logit, 1)[1].flatten() == y.flatten()).sum().item()
                self.cnt += y.size()[0]
                #print(torch.topk(logit, 1)[1].flatten(), y.flatten(), self.cnt)
                self.loss += loss.item() * y.size()[0]
            else:
                corrects = (y.flatten()*logit.flatten() > 0).int()
                self.acc += torch.sum(corrects).detach().item()
                self.cnt += y.size()[0]
                self.loss += loss.item() * y.size()[0]

    def get(self):
        return self.loss / self.cnt, self.acc * 100 / self.cnt

    def print_(self, epoch=None):
        now = datetime.now()
        now = now.strftime("%H:%M:%S")
        loss, acc = self.get()
        if epoch is not None:
            print("{} || {} epoch: {} Loss: {}, Accuracy: {}%".format(now, self.name, epoch, loss, acc), flush=True)
        elif self.epoch is not None:
            print("{} || {} epoch: {} Loss: {}, Accuracy: {}%".format(now, self.name, self.epoch, loss, acc), flush=True)
        else:
            print("{} || {} Loss: {}, Accuracy: {}%".format(now, self.name, loss, acc), flush=True)

class ProbStat():
    def __init__(self, name):
        self.name = name
        self.cnt = 0
        self.corr_cnt = 0
        self.wrong_cnt = 0

        self.corr_probs = 0
        self.wrong_probs = 0
        self.wrong_true_label = 0
        self.probs = 0

    def add(self, probs_all, y):
        if y.type() in ['torch.LongTensor', 'torch.cuda.LongTensor']:
            probs, pred_labels = torch.topk(probs_all, 1)
            bools = (pred_labels.flatten() == y.flatten()).float()
            self.corr_cnt += int(torch.sum(bools).detach().item())
            self.wrong_cnt += len(bools) - int(torch.sum(bools).detach().item())
            self.cnt += len(bools)

            self.corr_probs += torch.sum(probs.flatten() * bools).detach().item()
            self.wrong_probs += torch.sum(probs.flatten() * (1-bools)).detach().item()
            self.wrong_true_label += torch.sum(torch.gather(probs_all, 1, y.flatten().unsqueeze(1)).flatten() * (1-bools)).detach().item()
            self.probs += torch.sum(probs.flatten()).detach().item()

    def get(self):
        if self.wrong_cnt == 0:
            self.wrong_cnt = 1
            self.wrong_probs = -1

        return self.probs/self.cnt, self.corr_probs/self.corr_cnt, self.wrong_probs/self.wrong_cnt, self.wrong_true_label/ self.wrong_cnt, self.corr_cnt/self.cnt

    def print_(self, epoch=None):
        now = datetime.now()
        now = now.strftime("%H:%M:%S")
        tp, cp, wp, wtp, acc = self.get()
        print("{} || {} Acc: {}, All: {}, Correct: {}, Wrong: {}, WrongonTrue: {}".format(now, self.name, acc, tp, cp, wp, wtp), flush=True)

class GradStat():
    def __init__(self, name, epoch=None, grad=False):
        self.name = name
        self.cnt = 0
        self.grad_mean = 0
        self.grad_var = 0
        self.epoch = epoch
        self.dummy = not grad

    def add(self, model):
        if self.dummy:
            return

        with torch.no_grad():
            for p in model.parameters():
                self.grad_mean += torch.sum(p.grad)
                self.grad_var += torch.sum(torch.pow(p.grad - torch.mean(p.grad), 2))
                self.cnt += p.nelement()

    def get(self):
        if self.dummy:
            return []

        if self.cnt == 0:
            return 0, 0
        return self.grad_mean.item()/self.cnt, self.grad_var.item()/self.cnt

    def print_(self, epoch=None):
        if self.dummy:
            return

        now = datetime.now()
        now = now.strftime("%H:%M:%S")
        m, v = self.get()
        if epoch is not None:
            print("{} || {} epoch: {} GradMean: {}, GradVar: {}".format(now, self.name, epoch, m,v), flush=True)
        elif self.epoch is not None:
            print("{} || {} epoch: {} GradMean: {}, GradVar: {}".format(now, self.name, self.epoch, m, v), flush=True)
        else:
            print("{} || {} GradMean: {}, GradVar: {}".format(now, self.name, m, v), flush=True)

def train(model, train_loader, optimizer, criterion, m, train_stat, grad_stat=None, rescale=None, fix_last=False):
    device = next(model.parameters()).device

    model.train()
    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)
        logit = m(model(x))
        loss = criterion(logit, y)
        optimizer.zero_grad()
        loss.backward()
        if fix_last:
            model.last().zero_grad()
        if grad_stat:
            grad_stat.add(model)
        #print(model.seq[0].p.bias)
        optimizer.step()
        #print(model.seq[0].p.bias)
        if rescale is not None:
            model.rescale_last_layer(rescale)

        train_stat.add(logit, loss, y)
    #train_stat.print_()
    return train_stat.get()

def test(model, test_loader, criterion, m, test_stat):
    device = next(model.parameters()).device

    model.eval()

    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        logit = m(model(x))
        loss = criterion(logit, y)
        test_stat.add(logit, loss, y)
    #test_stat.print_()
    model.train()

    return test_stat.get()

def train_elast(model, train_loader, optimizer,  criterion, m, train_stat, grad_stat=None, rescale=None):
    device = next(model.parameters()).device

    model.train()
    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)
        logit = model.except_last(x)
        loss = criterion(logit, y)
        optimizer.zero_grad()
        loss.backward()
        if grad_stat:
            grad_stat.add(model)
        optimizer.step()
        if rescale is not None:
            model.rescale_last_layer(rescale)

        train_stat.add(logit, loss, y)
    #train_stat.print_()
    return train_stat.get()

def test_last(model, model_last, test_loader, criterion, m, test_stat):
    device = next(model.parameters()).device

    model.eval()

    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        logit = m(model_last(model(x)))
        loss = criterion(logit, y)
        test_stat.add(logit, loss, y)
    #test_stat.print_()
    model.train()

    return test_stat.get()

def get_prob(model, test_loader):
    device = next(model.parameters()).device
    m = nn.Softmax(dim=1)

    model.eval()
    test_stat = ProbStat('ProbStat')
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        logit = m(model(x))
        test_stat.add(logit, y)
    test_stat.print_()
    model.train()

    return test_stat.get()

def train_loop_early_stop(model, train_loader, valid_loader, optimizer, epochs, criterion = nn.NLLLoss(), m=nn.LogSoftmax(dim=1)):
    assert epochs > 0

    check_stop = EarlyStopping()
    for _ in range(epochs):
        loss_tr, acc_tr = train(model, train_loader, optimizer, criterion, m)
        loss_val, acc_val = test(model, valid_loader, criterion, m)
        check_stop(loss_val, model)
        if check_stop.early_stop:
            break
    return acc_tr, acc_val, loss_tr, loss_val

def train_loop2(model, train_loader, test_loader, optimizer, epochs, criterion = nn.NLLLoss(), m=nn.LogSoftmax(dim=1), thres=0, lr_decay=1):
    acc_tr = 0
    cur_epoch = 0
    while acc_tr < 100-thres:
        loss_tr, acc_tr = train(model, train_loader, optimizer, criterion, m)
        loss_te, acc_te = test(model, test_loader, criterion, m)
        optimizer.param_groups[0]['lr'] *= lr_decay
        cur_epoch += 1
        if cur_epoch >= epochs:
            break
    return acc_tr, acc_te, loss_tr, loss_te

def threshold(thres, acc, loss):
    if isinstance(thres, int):
        print(thres, acc, 'acc')
        return acc < 100 - thres

    elif isinstance(thres,float):
        print(loss, thres)
        return loss > thres

    assert(0)

def train_loop_elast(model, train_loader, test_loader, optimizer, epochs, criterion = nn.NLLLoss(), m=nn.LogSoftmax(dim=1), thres=0, lr_decay=1,
               return_epochs=False, rescale=None, report=False, grad=False, saver=None, scheduler=None, save_epochs=[],
               max_epoch=100000):
    report_arr = []
    if scheduler is not None:
        scheduler = scheduler(optimizer)

    print(scheduler)
    if epochs == 0:
        train_stat = Stat('Train', epoch=0, criterion=criterion)
        loss_tr, acc_tr = test(model, train_loader, criterion, m, train_stat)
        train_stat.print_()
        test_stat = Stat('Test', epoch=0, criterion=criterion)
        loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
        test_stat.print_()
        if saver is not None and 0 in save_epochs:
            train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                          'te_loss': loss_te}
            device = next(model.parameters()).device
            model = model.to('cpu')
            saver.save(model, device, train_info, the_base=False, name='init')
            print(f'init saved!')
        return acc_tr, acc_te, loss_tr, loss_te

    elif epochs < 0:
        cur_epoch = 0
        acc_tr = 0
        acc_te = 0
        loss_te = 1000000000
        loss_tr = 1000000000
        while threshold(thres, acc_tr, loss_tr) and cur_epoch < max_epoch:
            if saver is not None and cur_epoch in save_epochs:
                train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                              'te_loss': loss_te}
                device = next(model.parameters()).device
                model = model.to('cpu')
                saver.save(model, device, train_info, the_base=False, name=f'epoch_{cur_epoch}')
                print(f'{cur_epoch} saved!')
                model = model.to(device)
            cur_epoch +=1

            train_stat = Stat('Train', epoch=cur_epoch, criterion=criterion)
            grad_stat = GradStat('Grad', epoch=cur_epoch) if grad else None
            loss_tr, acc_tr = train_elast(model, train_loader, optimizer, criterion, m, train_stat, grad_stat, rescale)
            train_stat.print_()

            #test_stat = Stat('Test', epoch=cur_epoch, criterion=criterion)
            #loss_te, acc_te = test_elast(model, test_loader, criterion, m, test_stat)
            #test_stat.print_()

            optimizer.param_groups[0]['lr'] *= lr_decay
            report_arr.append([acc_tr, acc_te, loss_tr, loss_te])
            if scheduler is not None:
                scheduler.step()

        for _ in range(-epochs):
            if saver is not None and cur_epoch in save_epochs:
                train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                              'te_loss': loss_te}
                device = next(model.parameters()).device
                model = model.to('cpu')
                saver.save(model, device, train_info, the_base=False, name=f'epoch_{cur_epoch}')
                print(f'{cur_epoch} saved!')
                model = model.to(device)
            cur_epoch +=1

            train_stat = Stat('Train', epoch=cur_epoch, criterion=criterion)
            grad_stat = GradStat('Grad', epoch=cur_epoch) if grad else None
            loss_tr, acc_tr = train_elast(model, train_loader, optimizer, criterion, m, train_stat, grad_stat, rescale)
            train_stat.print_()

            #test_stat = Stat('Test', epoch=cur_epoch, criterion=criterion)
            #loss_te, acc_te = test_elast(model, test_loader, criterion, m, test_stat)
            #test_stat.print_()

            optimizer.param_groups[0]['lr'] *= lr_decay
            report_arr.append([acc_tr, acc_te, loss_tr, loss_te])
            if scheduler is not None:
                scheduler.step()
        if return_epochs:
            return acc_tr, acc_te, loss_tr, loss_te, cur_epoch
        elif report:
            return report_arr

        return acc_tr, acc_te, loss_tr, loss_te

    else:
        acc_tr = 0
        acc_te = 0
        loss_te = 1000000000
        loss_tr = 1000000000
        for cur_epoch in range(epochs):
            if saver is not None and cur_epoch in save_epochs:
                train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                              'te_loss': loss_te}
                device = next(model.parameters()).device
                model = model.to('cpu')
                saver.save(model, device, train_info, the_base=False, name=f'epoch_{cur_epoch}')
                print(f'{cur_epoch} saved!')
                model = model.to(device)
            train_stat = Stat('Train', epoch=cur_epoch, criterion=criterion)
            grad_stat = GradStat('Grad', epoch=cur_epoch) if grad else None
            loss_tr, acc_tr = train_elast(model, train_loader, optimizer, criterion, m, train_stat, grad_stat)
            train_stat.print_()
            if grad_stat is not None:
                grad_stat.print_()

            #test_stat = Stat('Test', epoch=cur_epoch, criterion=criterion)
            #loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
            #test_stat.print_()

            optimizer.param_groups[0]['lr'] *= lr_decay
            if grad_stat is not None:
                report_arr.append([acc_tr, acc_te, loss_tr, loss_te, *grad_stat.get()])
            else:
                report_arr.append([acc_tr, acc_te, loss_tr, loss_te])
            if scheduler is not None:
                scheduler.step()

    if report:
        return report_arr
    else:
        return acc_tr, acc_te, loss_tr, loss_te

def train_loop(model, train_loader, test_loader, optimizer, epochs, criterion = nn.NLLLoss(), m=nn.LogSoftmax(dim=1), thres=0, lr_decay=1,
               return_epochs=False, rescale=None, report=False, grad=False, saver=None, scheduler=None, save_epochs=[], fix_last=False,
               max_epoch=100000):
    report_arr = []
    if scheduler is not None:
        scheduler = scheduler(optimizer)

    print(scheduler)
    if epochs == 0:
        train_stat = Stat('Train', epoch=0, criterion=criterion)
        loss_tr, acc_tr = test(model, train_loader, criterion, m, train_stat)
        train_stat.print_()
        test_stat = Stat('Test', epoch=0, criterion=criterion)
        loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
        test_stat.print_()
        if saver is not None and 0 in save_epochs:
            train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                          'te_loss': loss_te}
            device = next(model.parameters()).device
            model = model.to('cpu')
            saver.save(model, device, train_info, the_base=False, name='init')
            print(f'init saved!')
        return acc_tr, acc_te, loss_tr, loss_te

    elif epochs < 0:
        cur_epoch = 0
        acc_tr = 0
        acc_te = 0
        loss_te = 1000000000
        loss_tr = 1000000000
        while threshold(thres, acc_tr, loss_tr) and cur_epoch < max_epoch:
            if saver is not None and cur_epoch in save_epochs:
                train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                              'te_loss': loss_te}
                device = next(model.parameters()).device
                model = model.to('cpu')
                saver.save(model, device, train_info, the_base=False, name=f'epoch_{cur_epoch}')
                print(f'{cur_epoch} saved!')
                model = model.to(device)
            cur_epoch +=1

            train_stat = Stat('Train', epoch=cur_epoch, criterion=criterion)
            grad_stat = GradStat('Grad', epoch=cur_epoch) if grad else None
            loss_tr, acc_tr = train(model, train_loader, optimizer, criterion, m, train_stat, grad_stat, rescale, fix_last)
            train_stat.print_()

            test_stat = Stat('Test', epoch=cur_epoch, criterion=criterion)
            loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
            test_stat.print_()

            optimizer.param_groups[0]['lr'] *= lr_decay
            report_arr.append([acc_tr, acc_te, loss_tr, loss_te])
            if scheduler is not None:
                scheduler.step()

        for _ in range(-epochs):
            if saver is not None and cur_epoch in save_epochs:
                train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                              'te_loss': loss_te}
                device = next(model.parameters()).device
                model = model.to('cpu')
                saver.save(model, device, train_info, the_base=False, name=f'epoch_{cur_epoch}')
                print(f'{cur_epoch} saved!')
                model = model.to(device)
            cur_epoch +=1

            train_stat = Stat('Train', epoch=cur_epoch, criterion=criterion)
            grad_stat = GradStat('Grad', epoch=cur_epoch) if grad else None
            loss_tr, acc_tr = train(model, train_loader, optimizer, criterion, m, train_stat, grad_stat, rescale, fix_last)
            train_stat.print_()

            test_stat = Stat('Test', epoch=cur_epoch, criterion=criterion)
            loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
            test_stat.print_()

            optimizer.param_groups[0]['lr'] *= lr_decay
            report_arr.append([acc_tr, acc_te, loss_tr, loss_te])
            if scheduler is not None:
                scheduler.step()
        if return_epochs:
            return acc_tr, acc_te, loss_tr, loss_te, cur_epoch
        elif report:
            return report_arr

        return acc_tr, acc_te, loss_tr, loss_te

    else:
        acc_tr = 0
        acc_te = 0
        loss_te = 1000000000
        loss_tr = 1000000000
        for cur_epoch in range(epochs):
            if saver is not None and cur_epoch in save_epochs:
                train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                              'te_loss': loss_te}
                device = next(model.parameters()).device
                model = model.to('cpu')
                saver.save(model, device, train_info, the_base=False, name=f'epoch_{cur_epoch}')
                print(f'{cur_epoch} saved!')
                model = model.to(device)
            train_stat = Stat('Train', epoch=cur_epoch, criterion=criterion)
            grad_stat = GradStat('Grad', epoch=cur_epoch) if grad else None
            loss_tr, acc_tr = train(model, train_loader, optimizer, criterion, m, train_stat, grad_stat, rescale, fix_last=fix_last)
            train_stat.print_()
            if grad_stat is not None:
                grad_stat.print_()

            test_stat = Stat('Test', epoch=cur_epoch, criterion=criterion)
            loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
            test_stat.print_()

            optimizer.param_groups[0]['lr'] *= lr_decay
            if grad_stat is not None:
                report_arr.append([acc_tr, acc_te, loss_tr, loss_te, *grad_stat.get()])
            else:
                report_arr.append([acc_tr, acc_te, loss_tr, loss_te])
            if scheduler is not None:
                scheduler.step()

    if report:
        return report_arr
    else:
        return acc_tr, acc_te, loss_tr, loss_te

def init_batch_norm(model, train_loader, cnt=1):
    acc_tr = 0
    cur_epoch = 0
    model.train()
    device = next(model.parameters()).device
    for _ in range(cnt):
        for x, y in train_loader:
            model(x.to(device))
    model.zero_grad()
    model.eval()
    return

