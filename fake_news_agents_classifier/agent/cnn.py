import json
import os

import h5py
import numpy as np
import tensorflow as tf
from joblib import load
from tensorflow.keras import layers
from tensorflow.keras.utils import register_keras_serializable

from utils.text_utils import TextProcessor

tokenizer = load(os.path.join(os.path.dirname(__file__), '..', 'model', 'cnn', 'dcnn_tokenizer.joblib'))

params_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'cnn', 'dcnn_params.json')
with open(params_path, 'r') as f:
    model_params = json.load(f)


@register_keras_serializable(package="CustomModels")
class DCNN(tf.keras.Model):
    # 0 Construtor da classe com passagem de parâmetros
    def __init__(self,
                 vocab_size,
                 emb_dim,
                 nb_filters,
                 ffn_units,
                 dropout_rate,
                 kernel_size1,
                 kernel_size2,
                 activation,
                 activation_dense,
                 activation_exit,
                 training=True,
                 name="dcnn"):
        super(DCNN, self).__init__(name=name)
        # 1 Gera matriz de palavras
        self.embedding = layers.Embedding(vocab_size, emb_dim, name="embedding")
        # 2 Gera os filtros de tamanho 2
        self.bigram = layers.Conv1D(filters=nb_filters, kernel_size=kernel_size1, padding='same', activation=activation,
                                    name="bigram")
        # 2.1 Gera os filtros de tamanho 3
        self.trigram = layers.Conv1D(filters=nb_filters, kernel_size=kernel_size2, padding='same',
                                     activation=activation, name="trigram")
        # 2.2 Gera os filtros de tamanho 4
        self.fourgram = layers.Conv1D(filters=nb_filters, kernel_size=kernel_size2, padding='same',
                                      activation=activation, name="fourgram")
        # 3 Etapa de maxpooling
        self.pool = layers.GlobalMaxPool1D(name="pool")

        # 4 Rede neural densa com ffn_unit definindo o numero de neuronios e função de ativação relu
        self.dense_1 = layers.Dense(units=ffn_units, activation=activation_dense, name="dense_1")
        # 4.1 Passagem do parametro de dropout para evitar overfetting
        self.dropout = layers.Dropout(rate=dropout_rate, name="dropout")
        # 4.2 Define a camada de saída com 1 bit e função de ativação sigmoid
        self.last_dense = layers.Dense(units=1, activation=activation_exit, name="last_dense")

    # Função que faz a "conexão" dos objetos da rede
    def call(self, inputs, training):
        # Matriz de palavras recebe o texto
        x = self.embedding(inputs)
        # Filtros da região 3 recebem a matriz de palavras
        x_1 = self.bigram(x)
        # Executa o maxpooling no bigram
        x_1 = self.pool(x_1)
        # Filtros da região 2 recebem a matriz de palavras
        x_2 = self.trigram(x)
        # Executa o maxpooling no trigram
        x_2 = self.pool(x_2)
        # Filtros da região 2 recebem a matriz de palavras
        x_3 = self.fourgram(x)
        # Executa o maxpooling no fourgram
        x_3 = self.pool(x_3)
        # Faz a concatenação após o max pooling
        merged = tf.concat([x_1, x_2, x_3], axis=-1)  # Return (batch_size, número de camadas (3) * nb_filters)
        # A camada primeira camada densa recebe o vetor concatenado
        merged = self.dense_1(merged)
        # Zera uma porção dos neurônios
        merged = self.dropout(merged, training=training)
        # Liga a camada de dropout a camada de saída
        output = self.last_dense(merged)

        return output

    def build(self, input_shape):
        super(DCNN, self).build(input_shape)

    def get_config(self):
        config = super(DCNN, self).get_config()
        config.update({
            'vocab_size': self.embedding.input_dim,
            'emb_dim': self.embedding.output_dim,
            'nb_filters': self.bigram.filters,
            'ffn_units': self.dense_1.units,
            'dropout_rate': self.dropout.rate,
            'kernel_size1': self.bigram.kernel_size[0],
            'kernel_size2': self.trigram.kernel_size[0],
            'activation': self.bigram.activation.__name__,
            'activation_dense': self.dense_1.activation.__name__,
            'activation_exit': self.last_dense.activation.__name__
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


vocab_size_real = len(tokenizer.subwords)
model = DCNN(
    vocab_size=model_params["vocab_size"],
    emb_dim=model_params["emb_dim"],
    nb_filters=model_params["nb_filters"],
    ffn_units=model_params["ffn_units"],
    dropout_rate=model_params["dropout_rate"],
    kernel_size1=model_params["kernel_size1"],
    kernel_size2=model_params["kernel_size2"],
    activation=model_params["activation"],
    activation_dense=model_params["activation_dense"],
    activation_exit=model_params["activation_exit"]
)

# Construir o modelo com input fake
dummy_input = np.random.randint(0, vocab_size_real, size=(1, 100))
dummy_input[dummy_input >= vocab_size_real] = vocab_size_real - 1
model(dummy_input, training=True)

weights_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'cnn', 'dcnn_pesos.weights.h5')

with h5py.File(weights_path, "r") as f:
    model.embedding.set_weights([
        f["embedding"]["vars"]["0"][()]
    ])

    model.bigram.set_weights([
        f["bigram"]["vars"]["0"][()],
        f["bigram"]["vars"]["1"][()]
    ])

    model.trigram.set_weights([
        f["layers"]["conv1d_1"]["vars"]["0"][()],
        f["layers"]["conv1d_1"]["vars"]["1"][()]
    ])

    model.fourgram.set_weights([
        f["fourgram"]["vars"]["0"][()],
        f["fourgram"]["vars"]["1"][()]
    ])

    model.dense_1.set_weights([
        f["dense_1"]["vars"]["0"][()],
        f["dense_1"]["vars"]["1"][()]
    ])

    model.last_dense.set_weights([
        f["last_dense"]["vars"]["0"][()],
        f["last_dense"]["vars"]["1"][()]
    ])


class CNNAnalyser:
    def __init__(self):
        self.text_processor = TextProcessor()

    def cnn_news_analyse(self, news):
        pre_processed_news = [tokenizer.encode(self.text_processor.preprocess(news))]
        result = model.predict(np.array(pre_processed_news))
        return result[0][0]
