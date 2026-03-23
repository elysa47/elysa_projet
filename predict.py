import numpy as np
import cv2

IMG_SIZE = 640


def predict(model, path):

    img = cv2.imread(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    inp = img / 255.0

    preds = model.predict(np.expand_dims(inp, 0))

    results = []

    for scale in preds:
        h, w = scale.shape[1:3]

        for y in range(h):
            for x in range(w):

                p = scale[0, y, x]

                obj = p[4]
                if obj < 0.5:
                    continue

                cls = np.argmax(p[5:])

                results.append([
                    obj,
                    cls,
                    p[0], p[1], p[2], p[3]
                ])

    return results