import copy
import numpy as np
import MNN
import cv2
from scipy.special import softmax


SANN_PATH = '/alg-secure-data/models/PT2/face_attribute/nas_mq_saved_models/subnet8/rank_0/HERONModelWrapperv2_fixed.sann'
IMG_PATHS = [
    '164631.jpg', # smile
    '166292.jpg', # no smile
    '166811.jpg', # smile
    '180780.jpg' # no smile
]
INPUT_SHAPE = (1, 3, 112, 112)
SMILE_THRESH = 0.6

interpreter = MNN.Interpreter(SANN_PATH)
session = interpreter.createSession()
input_tensor = interpreter.getSessionInput(session)
interpreter.resizeTensor(input_tensor, INPUT_SHAPE)
interpreter.resizeSession(session)

for path in IMG_PATHS:
    img_bytes = open(path, 'rb').read()    
    img_np = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
    cv2.cvtColor(img, cv2.COLOR_BGR2RGB, img)
    inputs = img.transpose(2, 0, 1)
    input_data = MNN.Tensor(INPUT_SHAPE, MNN.Halide_Type_Uint8,
        inputs.reshape(INPUT_SHAPE), MNN.Tensor_DimensionType_Caffe)
    input_tensor.copyFrom(input_data)
    interpreter.runSession(session)
    # outputs = interpreter.getSessionOutputAll(session)

    # outputs_mapping = {
    #     '~fc_2~Gemm_output_0': 'age',
    #     '~fc_4~Gemm_output_0': 'eyesopen',
    #     '~fc_7~Gemm_output_0': 'glass',
    #     '~fc_9~Gemm_output_0': 'mask',
    #     '~fc_11~Gemm_output_0': 'smile',
    #     '~fc_5~Gemm_output_0': 'gender',
    # }
    v = interpreter.getSessionOutput(session, '~fc_11~Gemm_output_0')    
    v_np = v.getNumpyData()
    output_data = MNN.Tensor(v_np.shape, MNN.Halide_Type_Float,
        v_np.astype(np.float32), MNN.Tensor_DimensionType_Caffe)
    v.copyToHostTensor(output_data)
    cls_score = copy.deepcopy(output_data.getNumpyData()).squeeze()
    scores = softmax(cls_score)
    conf = scores[1]
    # label = scores.argmax()
    if conf >= SMILE_THRESH:
        print(f'Image: {path}, is smile, with confidence: {conf}')
    else:
        print(f'Image: {path}, is not smile, with confidence: {conf}')