"""
使用说明：
0. 准备sann浮点和定点模型以及config文件
1. 先dump需要分析的文件, 命令说明： 
$ sann error_search --help
SANN VERSON: 0.9.0
SANN COMMIT: 1a94027aeadfe9951bc0252b155019fa38d782f4
usage: sann error_search --float=string --fixed=string --input_file=string --config=string [options] ... 
options:
  -f, --float         float model (string)
  -d, --fixed         fixed model (string)
  -i, --input_file    input file(.jpg,.bmp,.bin) (string)
  -t, --input_type    input file type: bin/image/txt (string [=image])
  -s, --save_path     save path (string [=./dump])
  -x, --save_txt      save txt file(default: false) (bool [=0])
  -c, --config        config file (string)
  -?, --help          print this message
举例：sann error_search -f clsm_float.sann -d clsm_fixed.sann -i images/test.jpg -t image -s save/ -c config.json
2.使用本脚本计算相似度
python /mnt/repo/sann_tool/sann/script/cmp_golden.py --float_path golden/float/ --fixed_path fixed2/float/
部分结果：
('dump_op_667_out0_1_160_7_7_nchw_cnt_7840.bin', 0.84537904479309)
('dump_op_664_out0_1_576_7_7_nchw_cnt_28224.bin', 0.9280709099001111)
('dump_op_658_out0_1_96_14_14_nchw_cnt_18816.bin', 0.9447414638650392)
('dump_op_688_out0_1_960_7_7_nchw_cnt_47040.bin', 0.9576568009131469)
('dump_op_631_out0_1_64_14_14_nchw_cnt_12544.bin', 0.967057387340704)
('dump_op_676_out0_1_160_7_7_nchw_cnt_7840.bin', 0.970996130655871)
('dump_op_516_out0_1_160_7_7_nchw_cnt_7840.bin', 0.9757744021581329)
('dump_op_685_out0_1_160_7_7_nchw_cnt_7840.bin', 0.9768335518804966)
('dump_op_550_out0_1_16_112_112_nchw_cnt_200704.bin', 0.9894001222955926)
('dump_op_628_out0_1_384_14_14_nchw_cnt_75264.bin', 0.9898699517347601)
以上命名关键字说明(第一条为例): 667: op的名称 out0: 输出tensor 0.84537904479309: 相似度
"""

import os
import numpy as np

def cosine_similarity(x, y):
    # method 1
    if x.size == 1:
        return 1
    res = np.array([[x[i] * y[i], x[i] * x[i], y[i] * y[i]] for i in range(x.size)])
    cos = sum(res[:, 0]) / (np.sqrt(sum(res[:, 1])) * np.sqrt(sum(res[:, 2])))
    return cos

def find_files(path, target, result):
    """
    Basic Description:
            查找目录中指定类型的所有文件
    Detailed Description:

    Args:
        path: 查找的目录
		target: 目标文件类型，比如".json"
		result: 找到的目标文件列表
    Returns:
		result: 找到的目标文件列表
    Raises:
        exceptions
    """
    files = os.listdir(path)
    for f in files:
        npath = path + '/' + f
        if (os.path.isfile(npath)):
            if (os.path.splitext(npath)[1] == target):
                result.append(npath)
        if (os.path.isdir(npath)):
            if (f[0] == '.'):
                pass
            else:
                find_files(npath, target, result)
    return result


def find_dirs(path):
    """
    Basic Description:
            查找目录中的所有一级目录

    Detailed Description:
    Args:
        path: 查找的目录
    Returns:
		result: 找到的目标一级目录列表
    Raises:
        exceptions
    """
    result = []
    files = os.listdir(path)
    for f in files:
        npath = path + '/' + f
        if (os.path.isdir(npath)):
            if (f[0] == '.'):
                pass
            else:
                result.append(npath)
    return result

def fixed_golden_cmp(fixedpath, goldenpath, func):
    evals = {}
    fixedfiles = []
    find_files(fixedpath, ".bin", fixedfiles)
    goldenfiles = []
    find_files(goldenpath, ".bin", goldenfiles)

    for f in fixedfiles:
        tdata = np.fromfile(f, dtype=np.float32)
        _f = f.split('/')[-1]
        goldenfile = goldenpath + '/' + _f

        if (goldenfile not in goldenfiles):
            continue
        print(_f)
        gtdata = np.fromfile(goldenfile, dtype=np.float32)
        # tdata = np.loadtxt(f)
        _eval = func(gtdata, tdata)
        evals[_f] = _eval

    new_evals = sorted(evals.items(), key=lambda d: d[1], reverse=False)
    return new_evals

def out_golden_cmp(outputpath, goldenpath, func):
    outdirs = find_dirs(outputpath)
    evals = {}
    for outdir in outdirs:
        d = os.path.split(outdir)[1]
        gt = np.fromfile(golenpath + '/' + d + ".bin", dtype=np.float32)
        _evals = {}
        fixedfiles = []
        find_files(outdir, ".bin", fixedfiles)
        for f in fixedfiles:
            tdata = np.fromfile(f, dtype=np.float32)
            # tdata = np.loadtxt(f)
            _eval = func(gt, tdata)
            _, f_ = os.path.split(f)
            _evals[f_] = _eval

        new_evals = sorted(_evals.items(),  key=lambda d: d[1], reverse=False)
        evals[d] = new_evals
    return evals

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--float_path")
    parser.add_argument("--fixed_path")
    parser.add_argument("--topk", required=False, default=10)
    args = parser.parse_args()
    golenpath = args.float_path
    fixed2path = args.fixed_path
    topk = args.topk
    print("#######################")
    evals2 = fixed_golden_cmp(fixed2path, golenpath, cosine_similarity)
    for _eval in evals2:
        if topk <= 0:
            break
        print(_eval)
        topk -= 1

