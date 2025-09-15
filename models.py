import tensorflow as tf
from tensorflow.keras.layers import (
Conv1D, BatchNormalization, MaxPooling1D, Dropout, Activation, Bidirectional, LSTM,
Dense, Input, LayerNormalization, MultiHeadAttention, Flatten, Add, GlobalAveragePooling1D,
Concatenate, AveragePooling1D, Cropping1D, Reshape, Multiply, TimeDistributed, Lambda
)
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K


class ChannelAttention(tf.keras.layers.Layer):
    def __init__(self, reduction_ratio=8, activation='relu', **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.activation = activation


    def build(self, input_shape):
        ch = input_shape[-1]
        self.dense_reduce = Dense(ch // self.reduction_ratio, activation=self.activation, kernel_initializer='he_normal')
        self.dense_expand = Dense(ch, activation='sigmoid', kernel_initializer='he_normal')
        self.global_pool = GlobalAveragePooling1D(keepdims=True)
        super().build(input_shape)


    def call(self, x):
        w = self.global_pool(x)
        w = self.dense_reduce(w)
        w = self.dense_expand(w)
        if K.ndim(x) == 2:
            w = K.expand_dims(w, axis=1)
        return Multiply()([x, w])



def time_domain_branch(input_shape):
    inp = Input(shape=input_shape)
    x = Conv1D(64, 10, padding='causal', activation='relu')(inp)
    x = BatchNormalization()(x)
    x = MaxPooling1D(4)(x)
    x = Dropout(0.2)(x)


    r = Conv1D(64, 10, padding='same')(x); r = BatchNormalization()(r); r = Activation('relu')(r)
    r = Conv1D(64, 10, padding='same')(r); r = BatchNormalization()(r)
    x = Add()([x, r])


    x = Conv1D(64, 10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(4)(x)
    x = Dropout(0.2)(x)


    r = Conv1D(64, 10, padding='same')(x); r = BatchNormalization()(r); r = Activation('relu')(r)
    r = Conv1D(64, 10, padding='same')(r); r = BatchNormalization()(r)
    x = Add()([x, r])


    x = Conv1D(64, 10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(4)(x)
    x = Dropout(0.2)(x)


    adj = Conv1D(64, 1, activation='relu')(inp)
    pooled = GlobalAveragePooling1D()(adj)
    T = x.shape[1]; F = pooled.shape[-1]
    rep = Dense(T * F, activation='relu')(pooled)
    rep = Reshape((T, F))(rep)


    attn = MultiHeadAttention(num_heads=4, key_dim=64)(query=x, key=x, value=rep)
    attn = LayerNormalization()(attn + x)


    x = Bidirectional(LSTM(64, activation='tanh', return_sequences=True))(attn)
    x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(32, activation='tanh', return_sequences=True))(x)
    return Model(inputs=inp, outputs=x)




def frequency_domain_branch(input_shape):
    inp = Input(shape=input_shape)
    x = tf.keras.layers.Lambda(lambda z: tf.math.atan(z))(inp)
    ssm = tf.keras.layers.Lambda(lambda z: tf.matmul(z, z, transpose_b=True))(x)
    transformer_layer = MultiHeadAttention(num_heads=4, key_dim=64)(ssm, ssm)
    x = LayerNormalization()(x + transformer_layer)


    x = Conv1D(128, 1, activation='relu')(x)
    x = Bidirectional(LSTM(64, activation='tanh', return_sequences=True))(x)
    x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(32, activation='tanh', return_sequences=True))(x)
    return Model(inputs=inp, outputs=x)



def build_ppg_model(seq_len: int, freq_steps: int):
    tm = time_domain_branch((seq_len, 1))
    fm = frequency_domain_branch((freq_steps, 1))

    t = tm.output
    f = fm.output

    f_down = AveragePooling1D(pool_size=4, strides=6, padding='valid')(f)
    f_align = Cropping1D((2, 2))(f_down)

    proj = Dense(64, activation='linear', name='shared_projection')
    t_proj = proj(t); f_proj = proj(f_align)

    attn_t = ChannelAttention()(t_proj)
    attn_f = ChannelAttention()(f_proj)
    w_t = Multiply()([t_proj, attn_t])
    w_f = Multiply()([f_proj, attn_f])
    cat = Concatenate(axis=-1)([w_t, w_f])

    cross = MultiHeadAttention(num_heads=4, key_dim=32)(query=f_proj, value=t_proj, key=t_proj)
    cross = LayerNormalization()(cross + f_proj)

    selfa = MultiHeadAttention(num_heads=4, key_dim=32)(query=cat, value=cat, key=cat)
    selfa = LayerNormalization()(selfa + cat)
    selfa = tf.keras.layers.TimeDistributed(Dense(64, activation='relu'), name='td_feature_reducer')(selfa)

    gate = Dense(selfa.shape[-1], activation='sigmoid')(Concatenate()([cross, selfa]))
    fused = Add()([
    Multiply()([gate, cross]),
    Multiply()([Lambda(lambda x: 1 - x)(gate), selfa])
    ])

    x = Flatten()(fused)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)
    out = Dense(4, activation='softmax')(x)

    return Model(inputs=[tm.input, fm.input], outputs=out)