# from tvm.script import ir as I
# from tvm.script import tir as T
# from tvm.script import relax as R

@I.ir_module
class Module:
    @T.prim_func(private=True)
    def fused_conv2d10_add5_add7(lv35: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(80), T.int64(1), T.int64(1), T.int64(160)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(80)), "float32"), lv24: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)), "float32"), T_add_intermediate_1: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(160)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(160)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv35[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv35[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(80), T.int64(1), T.int64(1), T.int64(160)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(80)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(80)):
            with T.sblock("T_add1"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], lv24[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + lv24[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d11_add8_relu5(lv42: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)), "float32"), param_0: T.Buffer((T.int64(480), T.int64(1), T.int64(1), T.int64(80)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(480)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(480)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(480)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(480)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(80)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv42[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv42[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(480), T.int64(1), T.int64(1), T.int64(80)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(480)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(480)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d12_add9_relu6(lv46: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(480)), "float32"), param_0: T.Buffer((T.int64(480), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(480)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(480)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(32), T.int64(32), T.int64(480)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(480)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(480)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(32), T.int64(32), T.int64(480)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv46[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(30) and T.int64(2) <= v_i2 and v_i2 < T.int64(30), lv46[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(480), T.int64(5), T.int64(5), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(480)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(480)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d13_add10(lv50: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(480)), "float32"), param_0: T.Buffer((T.int64(160), T.int64(1), T.int64(1), T.int64(480)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(160)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(480)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(480)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv50[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv50[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160), T.int64(1), T.int64(1), T.int64(480)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d14_add10(lv53: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(160), T.int64(3), T.int64(3), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(160)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(16), T.int64(16), T.int64(160)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(16), T.int64(16), T.int64(160)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv53[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(15) and T.int64(1) <= v_i2 and v_i2 < T.int64(15), lv53[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160), T.int64(3), T.int64(3), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d15_add11_relu7(lv56: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(640), T.int64(1), T.int64(1), T.int64(160)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(640)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv56[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv56[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640), T.int64(1), T.int64(1), T.int64(160)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d16_add11_relu7(lv60: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)), "float32"), param_0: T.Buffer((T.int64(640), T.int64(3), T.int64(3), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(640)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(16), T.int64(16), T.int64(640)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(16), T.int64(16), T.int64(640)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv60[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(15) and T.int64(1) <= v_i2 and v_i2 < T.int64(15), lv60[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640), T.int64(3), T.int64(3), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d17_add10_add12(lv64: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)), "float32"), param_0: T.Buffer((T.int64(160), T.int64(1), T.int64(1), T.int64(640)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(160)), "float32"), lv53: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32"), T_add_intermediate_1: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv64[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv64[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160), T.int64(1), T.int64(1), T.int64(640)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("T_add1"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], lv53[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + lv53[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d18_add11_relu7(lv90: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)), "float32"), param_0: T.Buffer((T.int64(640), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(640)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(18), T.int64(18), T.int64(640)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(640)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(18), T.int64(18), T.int64(640)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv90[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(16) and T.int64(2) <= v_i2 and v_i2 < T.int64(16), lv90[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640), T.int64(5), T.int64(5), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(640)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d19_add13_relu8(lv124: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(320), T.int64(1), T.int64(1), T.int64(160)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(320)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(320)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(320)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(320)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv124[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv124[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(320), T.int64(1), T.int64(1), T.int64(160)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(320)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(320)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d1_add1_relu1(lv3: T.Buffer((T.int64(256), T.int64(112), T.int64(112), T.int64(32)), "float32"), param_0: T.Buffer((T.int64(128), T.int64(3), T.int64(3), T.int64(32)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(128)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(128)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(114), T.int64(114), T.int64(32)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(128)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(128)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(114), T.int64(114), T.int64(32)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv3[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(113) and T.int64(1) <= v_i2 and v_i2 < T.int64(113), lv3[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(128), T.int64(3), T.int64(3), T.int64(32)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(128)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(128)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d20_add10_add12(lv128: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(320)), "float32"), param_0: T.Buffer((T.int64(160), T.int64(1), T.int64(1), T.int64(320)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(160)), "float32"), lv124: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32"), T_add_intermediate_1: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(320)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(320)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv128[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv128[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160), T.int64(1), T.int64(1), T.int64(320)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("T_add1"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], lv124[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + lv124[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d21_add10(lv143: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(160), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(160)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(18), T.int64(18), T.int64(160)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(18), T.int64(18), T.int64(160)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv143[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(16) and T.int64(2) <= v_i2 and v_i2 < T.int64(16), lv143[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160), T.int64(5), T.int64(5), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d22_add14_relu9(lv146: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(960), T.int64(1), T.int64(1), T.int64(160)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(960)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(960)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(160)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(960)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(960)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(160)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv146[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv146[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(960), T.int64(1), T.int64(1), T.int64(160)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(960)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(14), T.int64(14), T.int64(960)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d23_add15_relu10(lv150: T.Buffer((T.int64(256), T.int64(14), T.int64(14), T.int64(960)), "float32"), param_0: T.Buffer((T.int64(960), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(960)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(960)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(18), T.int64(18), T.int64(960)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(960)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(960)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(18), T.int64(18), T.int64(960)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv150[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(16) and T.int64(2) <= v_i2 and v_i2 < T.int64(16), lv150[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(960), T.int64(5), T.int64(5), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(960)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(960)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d24_add16(lv154: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(960)), "float32"), param_0: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(960)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(256)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(960)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(960)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv154[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv154[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256), T.int64(1), T.int64(1), T.int64(960)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d25_add16(lv157: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(256), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(256)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(11), T.int64(11), T.int64(256)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(11), T.int64(11), T.int64(256)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv157[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(9) and T.int64(2) <= v_i2 and v_i2 < T.int64(9), lv157[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256), T.int64(5), T.int64(5), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d26_add17_relu11(lv160: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(1024), T.int64(1), T.int64(1), T.int64(256)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1024)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(1024)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(1024)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(1024)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv160[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv160[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(1024), T.int64(1), T.int64(1), T.int64(256)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(1024)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(1024)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d27_add17_relu11(lv164: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(1024)), "float32"), param_0: T.Buffer((T.int64(1024), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1024)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(1024)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(11), T.int64(11), T.int64(1024)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(1024)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(1024)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(11), T.int64(11), T.int64(1024)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv164[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(9) and T.int64(2) <= v_i2 and v_i2 < T.int64(9), lv164[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(1024), T.int64(5), T.int64(5), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(1024)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(1024)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d28_add16_add18(lv168: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(1024)), "float32"), param_0: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(1024)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(256)), "float32"), lv157: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32"), T_add_intermediate_1: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(1024)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(1024)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv168[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv168[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256), T.int64(1), T.int64(1), T.int64(1024)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("T_add1"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], lv157[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + lv157[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d29_add16(lv172: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(256), T.int64(3), T.int64(3), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(256)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(9), T.int64(9), T.int64(256)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(9), T.int64(9), T.int64(256)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv172[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(8) and T.int64(1) <= v_i2 and v_i2 < T.int64(8), lv172[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256), T.int64(3), T.int64(3), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d2_add2(lv7: T.Buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(128)), "float32"), param_0: T.Buffer((T.int64(48), T.int64(1), T.int64(1), T.int64(128)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(48)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(48)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(128)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(48)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(128)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv7[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv7[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(48), T.int64(1), T.int64(1), T.int64(128)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(48)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d30_add19_relu12(lv224: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(512), T.int64(1), T.int64(1), T.int64(256)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(512)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(512)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(512)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(512)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv224[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv224[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(512), T.int64(1), T.int64(1), T.int64(256)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(512)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(512)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d31_add19_relu12(lv228: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(512)), "float32"), param_0: T.Buffer((T.int64(512), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(512)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(512)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(11), T.int64(11), T.int64(512)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(512)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(512)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(11), T.int64(11), T.int64(512)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv228[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(9) and T.int64(2) <= v_i2 and v_i2 < T.int64(9), lv228[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(512), T.int64(5), T.int64(5), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(512)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(512)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d32_add16_add18(lv232: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(512)), "float32"), param_0: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(512)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(256)), "float32"), lv221: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32"), T_add_intermediate_1: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(512)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(512)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv232[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv232[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256), T.int64(1), T.int64(1), T.int64(512)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("T_add1"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], lv221[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + lv221[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d33_add15_relu10(lv278: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(960), T.int64(1), T.int64(1), T.int64(256)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(960)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(960)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(256)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(960)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(960)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv278[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv278[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(960), T.int64(1), T.int64(1), T.int64(256)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(960)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(7), T.int64(7), T.int64(960)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d34_add20_relu13(lv283: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(960)), "float32"), param_0: T.Buffer((T.int64(1280), T.int64(1), T.int64(1), T.int64(960)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1280)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(1280)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(960)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(1280)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(1280)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(1), T.int64(1), T.int64(960)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv283[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv283[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(1), T.int64(1), T.int64(1280), T.int64(1), T.int64(1), T.int64(960)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(1), T.int64(1), T.int64(1280)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), v_ax1, v_ax2, v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), v_ax1, v_ax2, v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(1), T.int64(1), T.int64(1280)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d3_add2(lv10: T.Buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(48)), "float32"), param_0: T.Buffer((T.int64(48), T.int64(3), T.int64(3), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(48)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(48)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(58), T.int64(58), T.int64(48)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(48)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(58), T.int64(58), T.int64(48)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv10[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(57) and T.int64(1) <= v_i2 and v_i2 < T.int64(57), lv10[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(48), T.int64(3), T.int64(3), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(48)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d4_add3_relu2(lv13: T.Buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(48)), "float32"), param_0: T.Buffer((T.int64(192), T.int64(1), T.int64(1), T.int64(48)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(192)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(192)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(48)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(192)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(192)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(48)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv13[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv13[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(192), T.int64(1), T.int64(1), T.int64(48)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(192)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(56), T.int64(56), T.int64(192)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d5_add4_relu3(lv17: T.Buffer((T.int64(256), T.int64(56), T.int64(56), T.int64(192)), "float32"), param_0: T.Buffer((T.int64(192), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(192)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(192)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(60), T.int64(60), T.int64(192)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(192)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(192)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(60), T.int64(60), T.int64(192)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv17[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(58) and T.int64(2) <= v_i2 and v_i2 < T.int64(58), lv17[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(192), T.int64(5), T.int64(5), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(192)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(192)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d6_add5(lv21: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(192)), "float32"), param_0: T.Buffer((T.int64(80), T.int64(1), T.int64(1), T.int64(192)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(80)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(192)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(192)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv21[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv21[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(80), T.int64(1), T.int64(1), T.int64(192)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(80)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d7_add5(lv24: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)), "float32"), param_0: T.Buffer((T.int64(80), T.int64(3), T.int64(3), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(80)), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(30), T.int64(30), T.int64(80)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(30), T.int64(30), T.int64(80)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv24[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(29) and T.int64(1) <= v_i2 and v_i2 < T.int64(29), lv24[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(80), T.int64(3), T.int64(3), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(80)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d8_add6_relu4(lv27: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)), "float32"), param_0: T.Buffer((T.int64(160), T.int64(1), T.int64(1), T.int64(80)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(160)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(160)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(80)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(160)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(160)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(80)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv27[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv27[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(160), T.int64(1), T.int64(1), T.int64(80)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(160)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(160)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d9_add6_relu4(lv31: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(160), T.int64(3), T.int64(3), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(160)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(160)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(30), T.int64(30), T.int64(160)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(160)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(28), T.int64(28), T.int64(160)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(30), T.int64(30), T.int64(160)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv31[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(29) and T.int64(1) <= v_i2 and v_i2 < T.int64(29), lv31[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(160), T.int64(3), T.int64(3), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(160)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(28), T.int64(28), T.int64(160)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d_add_relu(lv: T.Buffer((T.int64(256), T.int64(224), T.int64(224), T.int64(3)), "float32"), param_0: T.Buffer((T.int64(32), T.int64(3), T.int64(3), T.int64(3)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(32)), "float32"), compute_intermediate: T.Buffer((T.int64(256), T.int64(112), T.int64(112), T.int64(32)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(256), T.int64(226), T.int64(226), T.int64(3)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(112), T.int64(112), T.int64(32)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(112), T.int64(112), T.int64(32)))
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(226), T.int64(226), T.int64(3)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(225) and T.int64(1) <= v_i2 and v_i2 < T.int64(225), lv[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(256), T.int64(112), T.int64(112), T.int64(32), T.int64(3), T.int64(3), T.int64(3)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(112), T.int64(112), T.int64(32)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[T.int64(0), T.int64(0), T.int64(0), v_ax3]
        for i0, i1, i2, i3 in T.grid(T.int64(256), T.int64(112), T.int64(112), T.int64(32)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_matmul_add21(lv288: T.Buffer((T.int64(256), T.int64(1280)), "float32"), param_0: T.Buffer((T.int64(1280), T.int64(1000)), "float32"), param_1: T.Buffer((T.int64(1000),), "float32"), T_add_intermediate: T.Buffer((T.int64(256), T.int64(1000)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        matmul_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(1000)))
        for i0, i1, k in T.grid(T.int64(256), T.int64(1000), T.int64(1280)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(lv288[v_i0, v_k], param_0[v_k, v_i1])
                T.writes(matmul_intermediate[v_i0, v_i1])
                with T.init():
                    matmul_intermediate[v_i0, v_i1] = T.float32(0.0)
                matmul_intermediate[v_i0, v_i1] = matmul_intermediate[v_i0, v_i1] + lv288[v_i0, v_k] * param_0[v_k, v_i1]
        for ax0, ax1 in T.grid(T.int64(256), T.int64(1000)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(matmul_intermediate[v_ax0, v_ax1], param_1[v_ax1])
                T.writes(T_add_intermediate[v_ax0, v_ax1])
                T_add_intermediate[v_ax0, v_ax1] = matmul_intermediate[v_ax0, v_ax1] + param_1[v_ax1]

    @T.prim_func(private=True)
    def fused_transpose1_reshape(lv287: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(1280)), "float32"), T_reshape_intermediate: T.Buffer((T.int64(256), T.int64(1280)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        T_transpose_intermediate = T.sblock_alloc_buffer((T.int64(256), T.int64(1280), T.int64(1), T.int64(1)))
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(1280), T.int64(1), T.int64(1)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv287[v_ax0, v_ax2, v_ax3, v_ax1])
                T.writes(T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = lv287[v_ax0, v_ax2, v_ax3, v_ax1]
        for ax0, ax1 in T.grid(T.int64(256), T.int64(1280)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(T_transpose_intermediate[(v_ax1 // T.int64(1280) + v_ax0) % T.int64(256), v_ax1 % T.int64(1280), T.int64(0), T.int64(0)])
                T.writes(T_reshape_intermediate[v_ax0, v_ax1])
                T_reshape_intermediate[v_ax0, v_ax1] = T_transpose_intermediate[(v_ax1 // T.int64(1280) + v_ax0) % T.int64(256), v_ax1 % T.int64(1280), T.int64(0), T.int64(0)]

    @T.prim_func(private=True)
    def mean(lv282: T.Buffer((T.int64(256), T.int64(7), T.int64(7), T.int64(960)), "float32"), T_divide: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(960)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.noalias": True})
        # with T.sblock("root"):
        lv282_red = T.sblock_alloc_buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(960)))
        for ax0, ax1, ax2, ax3, k1, k2 in T.grid(T.int64(256), T.int64(1), T.int64(1), T.int64(960), T.int64(7), T.int64(7)):
            with T.sblock("lv282_red"):
                v_ax0, v_ax1, v_ax2, v_ax3, v_k1, v_k2 = T.axis.remap("SSSSRR", [ax0, ax1, ax2, ax3, k1, k2])
                T.reads(lv282[v_ax0, v_k1, v_k2, v_ax3])
                T.writes(lv282_red[v_ax0, v_ax1, v_ax2, v_ax3])
                with T.init():
                    lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] = T.float32(0.0)
                lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] = lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] + lv282[v_ax0, v_k1, v_k2, v_ax3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(1), T.int64(1), T.int64(960)):
            with T.sblock("T_divide"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv282_red[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_divide[v_ax0, v_ax1, v_ax2, v_ax3])
                T_divide[v_ax0, v_ax1, v_ax2, v_ax3] = lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(49.0)

    @T.prim_func(private=True)
    def transpose(x: T.Buffer((T.int64(256), T.int64(3), T.int64(224), T.int64(224)), "float32"), T_transpose: T.Buffer((T.int64(256), T.int64(224), T.int64(224), T.int64(3)), "float32")):
        T.func_attr({"op_pattern": 2, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(256), T.int64(224), T.int64(224), T.int64(3)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(x[v_ax0, v_ax3, v_ax1, v_ax2])
                T.writes(T_transpose[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose[v_ax0, v_ax1, v_ax2, v_ax3] = x[v_ax0, v_ax3, v_ax1, v_ax2]

    @R.function
    def main(x: R.Tensor((256, 3, 224, 224), dtype="float32")) -> R.Tensor((256, 1000), dtype="float32"):
        R.func_attr({"num_input": 1})
        cls = Module
        with R.dataflow():
            lv = R.call_tir(cls.transpose, (x,), out_sinfo=R.Tensor((256, 224, 224, 3), dtype="float32"))
            lv_1 = R.call_tir(cls.fused_conv2d_add_relu, (lv, metadata["relax.expr.Constant"][0], metadata["relax.expr.Constant"][1]), out_sinfo=R.Tensor((256, 112, 112, 32), dtype="float32"))
            lv1 = R.call_tir(cls.fused_conv2d1_add1_relu1, (lv_1, metadata["relax.expr.Constant"][2], metadata["relax.expr.Constant"][3]), out_sinfo=R.Tensor((256, 56, 56, 128), dtype="float32"))
            lv2 = R.call_tir(cls.fused_conv2d2_add2, (lv1, metadata["relax.expr.Constant"][4], metadata["relax.expr.Constant"][5]), out_sinfo=R.Tensor((256, 56, 56, 48), dtype="float32"))
            lv3 = R.call_tir(cls.fused_conv2d3_add2, (lv2, metadata["relax.expr.Constant"][6], metadata["relax.expr.Constant"][7]), out_sinfo=R.Tensor((256, 56, 56, 48), dtype="float32"))
            lv4 = R.call_tir(cls.fused_conv2d4_add3_relu2, (lv3, metadata["relax.expr.Constant"][8], metadata["relax.expr.Constant"][9]), out_sinfo=R.Tensor((256, 56, 56, 192), dtype="float32"))
            lv5 = R.call_tir(cls.fused_conv2d5_add4_relu3, (lv4, metadata["relax.expr.Constant"][10], metadata["relax.expr.Constant"][11]), out_sinfo=R.Tensor((256, 28, 28, 192), dtype="float32"))
            lv6 = R.call_tir(cls.fused_conv2d6_add5, (lv5, metadata["relax.expr.Constant"][12], metadata["relax.expr.Constant"][13]), out_sinfo=R.Tensor((256, 28, 28, 80), dtype="float32"))
            lv7 = R.call_tir(cls.fused_conv2d7_add5, (lv6, metadata["relax.expr.Constant"][14], metadata["relax.expr.Constant"][15]), out_sinfo=R.Tensor((256, 28, 28, 80), dtype="float32"))
            lv8 = R.call_tir(cls.fused_conv2d8_add6_relu4, (lv7, metadata["relax.expr.Constant"][16], metadata["relax.expr.Constant"][17]), out_sinfo=R.Tensor((256, 28, 28, 160), dtype="float32"))
            lv9 = R.call_tir(cls.fused_conv2d9_add6_relu4, (lv8, metadata["relax.expr.Constant"][18], metadata["relax.expr.Constant"][19]), out_sinfo=R.Tensor((256, 28, 28, 160), dtype="float32"))
            lv10 = R.call_tir(cls.fused_conv2d10_add5_add7, (lv9, metadata["relax.expr.Constant"][20], metadata["relax.expr.Constant"][21], lv6), out_sinfo=R.Tensor((256, 28, 28, 80), dtype="float32"))
            lv11 = R.call_tir(cls.fused_conv2d7_add5, (lv10, metadata["relax.expr.Constant"][22], metadata["relax.expr.Constant"][23]), out_sinfo=R.Tensor((256, 28, 28, 80), dtype="float32"))
            lv12 = R.call_tir(cls.fused_conv2d11_add8_relu5, (lv11, metadata["relax.expr.Constant"][24], metadata["relax.expr.Constant"][25]), out_sinfo=R.Tensor((256, 28, 28, 480), dtype="float32"))
            lv13 = R.call_tir(cls.fused_conv2d12_add9_relu6, (lv12, metadata["relax.expr.Constant"][26], metadata["relax.expr.Constant"][27]), out_sinfo=R.Tensor((256, 14, 14, 480), dtype="float32"))
            lv14 = R.call_tir(cls.fused_conv2d13_add10, (lv13, metadata["relax.expr.Constant"][28], metadata["relax.expr.Constant"][29]), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv15 = R.call_tir(cls.fused_conv2d14_add10, (lv14, metadata["relax.expr.Constant"][30], metadata["relax.expr.Constant"][31]), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv16 = R.call_tir(cls.fused_conv2d15_add11_relu7, (lv15, metadata["relax.expr.Constant"][32], metadata["relax.expr.Constant"][33]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv17 = R.call_tir(cls.fused_conv2d16_add11_relu7, (lv16, metadata["relax.expr.Constant"][34], metadata["relax.expr.Constant"][35]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv18 = R.call_tir(cls.fused_conv2d17_add10_add12, (lv17, metadata["relax.expr.Constant"][36], metadata["relax.expr.Constant"][37], lv14), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv19 = R.call_tir(cls.fused_conv2d14_add10, (lv18, metadata["relax.expr.Constant"][38], metadata["relax.expr.Constant"][39]), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv20 = R.call_tir(cls.fused_conv2d15_add11_relu7, (lv19, metadata["relax.expr.Constant"][40], metadata["relax.expr.Constant"][41]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv21 = R.call_tir(cls.fused_conv2d16_add11_relu7, (lv20, metadata["relax.expr.Constant"][42], metadata["relax.expr.Constant"][43]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv22 = R.call_tir(cls.fused_conv2d17_add10_add12, (lv21, metadata["relax.expr.Constant"][44], metadata["relax.expr.Constant"][45], lv18), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv23 = R.call_tir(cls.fused_conv2d14_add10, (lv22, metadata["relax.expr.Constant"][46], metadata["relax.expr.Constant"][47]), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv24 = R.call_tir(cls.fused_conv2d15_add11_relu7, (lv23, metadata["relax.expr.Constant"][48], metadata["relax.expr.Constant"][49]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv25 = R.call_tir(cls.fused_conv2d18_add11_relu7, (lv24, metadata["relax.expr.Constant"][50], metadata["relax.expr.Constant"][51]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv26 = R.call_tir(cls.fused_conv2d17_add10_add12, (lv25, metadata["relax.expr.Constant"][52], metadata["relax.expr.Constant"][53], lv22), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv27 = R.call_tir(cls.fused_conv2d14_add10, (lv26, metadata["relax.expr.Constant"][54], metadata["relax.expr.Constant"][55]), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv28 = R.call_tir(cls.fused_conv2d15_add11_relu7, (lv27, metadata["relax.expr.Constant"][56], metadata["relax.expr.Constant"][57]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv29 = R.call_tir(cls.fused_conv2d16_add11_relu7, (lv28, metadata["relax.expr.Constant"][58], metadata["relax.expr.Constant"][59]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv30 = R.call_tir(cls.fused_conv2d17_add10_add12, (lv29, metadata["relax.expr.Constant"][60], metadata["relax.expr.Constant"][61], lv26), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv31 = R.call_tir(cls.fused_conv2d14_add10, (lv30, metadata["relax.expr.Constant"][62], metadata["relax.expr.Constant"][63]), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv32 = R.call_tir(cls.fused_conv2d15_add11_relu7, (lv31, metadata["relax.expr.Constant"][64], metadata["relax.expr.Constant"][65]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv33 = R.call_tir(cls.fused_conv2d17_add10_add12, (lv32, metadata["relax.expr.Constant"][66], metadata["relax.expr.Constant"][67], lv30), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv34 = R.call_tir(cls.fused_conv2d19_add13_relu8, (lv33, metadata["relax.expr.Constant"][68], metadata["relax.expr.Constant"][69]), out_sinfo=R.Tensor((256, 14, 14, 320), dtype="float32"))
            lv35 = R.call_tir(cls.fused_conv2d20_add10_add12, (lv34, metadata["relax.expr.Constant"][70], metadata["relax.expr.Constant"][71], lv33), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv36 = R.call_tir(cls.fused_conv2d14_add10, (lv35, metadata["relax.expr.Constant"][72], metadata["relax.expr.Constant"][73]), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv37 = R.call_tir(cls.fused_conv2d15_add11_relu7, (lv36, metadata["relax.expr.Constant"][74], metadata["relax.expr.Constant"][75]), out_sinfo=R.Tensor((256, 14, 14, 640), dtype="float32"))
            lv38 = R.call_tir(cls.fused_conv2d17_add10_add12, (lv37, metadata["relax.expr.Constant"][76], metadata["relax.expr.Constant"][77], lv35), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv39 = R.call_tir(cls.fused_conv2d21_add10, (lv38, metadata["relax.expr.Constant"][78], metadata["relax.expr.Constant"][79]), out_sinfo=R.Tensor((256, 14, 14, 160), dtype="float32"))
            lv40 = R.call_tir(cls.fused_conv2d22_add14_relu9, (lv39, metadata["relax.expr.Constant"][80], metadata["relax.expr.Constant"][81]), out_sinfo=R.Tensor((256, 14, 14, 960), dtype="float32"))
            lv41 = R.call_tir(cls.fused_conv2d23_add15_relu10, (lv40, metadata["relax.expr.Constant"][82], metadata["relax.expr.Constant"][83]), out_sinfo=R.Tensor((256, 7, 7, 960), dtype="float32"))
            lv42 = R.call_tir(cls.fused_conv2d24_add16, (lv41, metadata["relax.expr.Constant"][84], metadata["relax.expr.Constant"][85]), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv43 = R.call_tir(cls.fused_conv2d25_add16, (lv42, metadata["relax.expr.Constant"][86], metadata["relax.expr.Constant"][87]), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv44 = R.call_tir(cls.fused_conv2d26_add17_relu11, (lv43, metadata["relax.expr.Constant"][88], metadata["relax.expr.Constant"][89]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv45 = R.call_tir(cls.fused_conv2d27_add17_relu11, (lv44, metadata["relax.expr.Constant"][90], metadata["relax.expr.Constant"][91]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv46 = R.call_tir(cls.fused_conv2d28_add16_add18, (lv45, metadata["relax.expr.Constant"][92], metadata["relax.expr.Constant"][93], lv42), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv47 = R.call_tir(cls.fused_conv2d29_add16, (lv46, metadata["relax.expr.Constant"][94], metadata["relax.expr.Constant"][95]), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv48 = R.call_tir(cls.fused_conv2d26_add17_relu11, (lv47, metadata["relax.expr.Constant"][96], metadata["relax.expr.Constant"][97]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv49 = R.call_tir(cls.fused_conv2d27_add17_relu11, (lv48, metadata["relax.expr.Constant"][98], metadata["relax.expr.Constant"][99]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv50 = R.call_tir(cls.fused_conv2d28_add16_add18, (lv49, metadata["relax.expr.Constant"][100], metadata["relax.expr.Constant"][101], lv46), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv51 = R.call_tir(cls.fused_conv2d29_add16, (lv50, metadata["relax.expr.Constant"][102], metadata["relax.expr.Constant"][103]), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv52 = R.call_tir(cls.fused_conv2d26_add17_relu11, (lv51, metadata["relax.expr.Constant"][104], metadata["relax.expr.Constant"][105]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv53 = R.call_tir(cls.fused_conv2d27_add17_relu11, (lv52, metadata["relax.expr.Constant"][106], metadata["relax.expr.Constant"][107]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv54 = R.call_tir(cls.fused_conv2d28_add16_add18, (lv53, metadata["relax.expr.Constant"][108], metadata["relax.expr.Constant"][109], lv50), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv55 = R.call_tir(cls.fused_conv2d26_add17_relu11, (lv54, metadata["relax.expr.Constant"][110], metadata["relax.expr.Constant"][111]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv56 = R.call_tir(cls.fused_conv2d28_add16_add18, (lv55, metadata["relax.expr.Constant"][112], metadata["relax.expr.Constant"][113], lv54), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv57 = R.call_tir(cls.fused_conv2d29_add16, (lv56, metadata["relax.expr.Constant"][114], metadata["relax.expr.Constant"][115]), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv58 = R.call_tir(cls.fused_conv2d26_add17_relu11, (lv57, metadata["relax.expr.Constant"][116], metadata["relax.expr.Constant"][117]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv59 = R.call_tir(cls.fused_conv2d28_add16_add18, (lv58, metadata["relax.expr.Constant"][118], metadata["relax.expr.Constant"][119], lv56), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv60 = R.call_tir(cls.fused_conv2d29_add16, (lv59, metadata["relax.expr.Constant"][120], metadata["relax.expr.Constant"][121]), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv61 = R.call_tir(cls.fused_conv2d30_add19_relu12, (lv60, metadata["relax.expr.Constant"][122], metadata["relax.expr.Constant"][123]), out_sinfo=R.Tensor((256, 7, 7, 512), dtype="float32"))
            lv62 = R.call_tir(cls.fused_conv2d31_add19_relu12, (lv61, metadata["relax.expr.Constant"][124], metadata["relax.expr.Constant"][125]), out_sinfo=R.Tensor((256, 7, 7, 512), dtype="float32"))
            lv63 = R.call_tir(cls.fused_conv2d32_add16_add18, (lv62, metadata["relax.expr.Constant"][126], metadata["relax.expr.Constant"][127], lv59), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv64 = R.call_tir(cls.fused_conv2d25_add16, (lv63, metadata["relax.expr.Constant"][128], metadata["relax.expr.Constant"][129]), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv65 = R.call_tir(cls.fused_conv2d26_add17_relu11, (lv64, metadata["relax.expr.Constant"][130], metadata["relax.expr.Constant"][131]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv66 = R.call_tir(cls.fused_conv2d27_add17_relu11, (lv65, metadata["relax.expr.Constant"][132], metadata["relax.expr.Constant"][133]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv67 = R.call_tir(cls.fused_conv2d28_add16_add18, (lv66, metadata["relax.expr.Constant"][134], metadata["relax.expr.Constant"][135], lv63), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv68 = R.call_tir(cls.fused_conv2d26_add17_relu11, (lv67, metadata["relax.expr.Constant"][136], metadata["relax.expr.Constant"][137]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv69 = R.call_tir(cls.fused_conv2d28_add16_add18, (lv68, metadata["relax.expr.Constant"][138], metadata["relax.expr.Constant"][139], lv67), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv70 = R.call_tir(cls.fused_conv2d26_add17_relu11, (lv69, metadata["relax.expr.Constant"][140], metadata["relax.expr.Constant"][141]), out_sinfo=R.Tensor((256, 7, 7, 1024), dtype="float32"))
            lv71 = R.call_tir(cls.fused_conv2d28_add16_add18, (lv70, metadata["relax.expr.Constant"][142], metadata["relax.expr.Constant"][143], lv69), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv72 = R.call_tir(cls.fused_conv2d25_add16, (lv71, metadata["relax.expr.Constant"][144], metadata["relax.expr.Constant"][145]), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv73 = R.call_tir(cls.fused_conv2d30_add19_relu12, (lv72, metadata["relax.expr.Constant"][146], metadata["relax.expr.Constant"][147]), out_sinfo=R.Tensor((256, 7, 7, 512), dtype="float32"))
            lv74 = R.call_tir(cls.fused_conv2d32_add16_add18, (lv73, metadata["relax.expr.Constant"][148], metadata["relax.expr.Constant"][149], lv71), out_sinfo=R.Tensor((256, 7, 7, 256), dtype="float32"))
            lv75 = R.call_tir(cls.fused_conv2d33_add15_relu10, (lv74, metadata["relax.expr.Constant"][150], metadata["relax.expr.Constant"][151]), out_sinfo=R.Tensor((256, 7, 7, 960), dtype="float32"))
            lv283 = R.call_tir(cls.mean, (lv75,), out_sinfo=R.Tensor((256, 1, 1, 960), dtype="float32"))
            lv76 = R.call_tir(cls.fused_conv2d34_add20_relu13, (lv283, metadata["relax.expr.Constant"][152], metadata["relax.expr.Constant"][153]), out_sinfo=R.Tensor((256, 1, 1, 1280), dtype="float32"))
            lv77 = R.call_tir(cls.fused_transpose1_reshape, (lv76,), out_sinfo=R.Tensor((256, 1280), dtype="float32"))
            gv = R.call_tir(cls.fused_matmul_add21, (lv77, metadata["relax.expr.Constant"][154], metadata["relax.expr.Constant"][155]), out_sinfo=R.Tensor((256, 1000), dtype="float32"))
            R.output(gv)
        return gv

# Metadata omitted. Use show_meta=True in script() method to show it.