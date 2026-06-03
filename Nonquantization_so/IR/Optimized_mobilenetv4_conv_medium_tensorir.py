# from tvm.script import ir as I
# from tvm.script import tir as T
# from tvm.script import relax as R

@I.ir_module
class Module:
    @T.prim_func(private=True)
    def conv2d1(lv4: T.Buffer((T.int64(1), T.int64(112), T.int64(112), T.int64(32)), "float32"), B: T.Buffer((T.int64(128), T.int64(3), T.int64(3), T.int64(32)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(128)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(114), T.int64(114), T.int64(32)))
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(128)))
        for nn_0_yy_0_xx_0_fused_fused in T.parallel(T.int64(56), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for ff_0, nn_1, yy_1, xx_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(2)):
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(29), T.int64(5)):
                    for ax3_fused in T.vectorized(T.int64(32)):
                        with T.sblock("pad_temp"):
                            v_i0 = T.axis.spatial(T.int64(1), ax0)
                            v_i1 = T.axis.spatial(T.int64(114), nn_0_yy_0_xx_0_fused_fused // T.int64(14) * T.int64(28) + ax1)
                            v_i2 = T.axis.spatial(T.int64(114), nn_0_yy_0_xx_0_fused_fused % T.int64(14) * T.int64(8) + xx_1 * T.int64(4) + ax2)
                            v_i3 = T.axis.spatial(T.int64(32), ax3_fused)
                            T.reads(lv4[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                            T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                            pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(113) and T.int64(1) <= v_i2 and v_i2 < T.int64(113), lv4[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
                for ff_1 in range(T.int64(1)):
                    for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(2), T.int64(2), T.int64(16), T.int64(1), T.int64(7), T.int64(1)):
                        for ff_3_fused_init in T.vectorized(T.int64(8)):
                            with T.sblock("conv2d_nhwc_init"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                                v_yy = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_fused_fused // T.int64(14) * T.int64(14) + yy_1 * T.int64(14) + yy_2_init * T.int64(7) + yy_3_init)
                                v_xx = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_fused_fused % T.int64(14) * T.int64(4) + xx_1 * T.int64(2) + xx_2_init + xx_3_init)
                                v_ff = T.axis.spatial(T.int64(128), ff_0 * T.int64(128) + ff_1 * T.int64(128) + ff_2_init * T.int64(8) + ff_3_fused_init)
                                T.reads()
                                T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                    for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(3), T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(2), T.int64(16), T.int64(1), T.int64(3), T.int64(32), T.int64(1), T.int64(7), T.int64(1)):
                        for ff_3_fused in T.vectorized(T.int64(8)):
                            with T.sblock("conv2d_nhwc_update"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                                v_yy = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_fused_fused // T.int64(14) * T.int64(14) + yy_1 * T.int64(14) + yy_2 * T.int64(7) + yy_3)
                                v_xx = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_fused_fused % T.int64(14) * T.int64(4) + xx_1 * T.int64(2) + xx_2 + xx_3)
                                v_ff = T.axis.spatial(T.int64(128), ff_0 * T.int64(128) + ff_1 * T.int64(128) + ff_2 * T.int64(8) + ff_3_fused)
                                v_ry = T.axis.reduce(T.int64(3), ry_0 + ry_1)
                                v_rx = T.axis.reduce(T.int64(3), rx_0 * T.int64(3) + rx_1)
                                v_rc = T.axis.reduce(T.int64(32), rc_0 * T.int64(32) + rc_1)
                                T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                                T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                    for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(14), T.int64(2), T.int64(128)):
                        with T.sblock("conv2d_nhwc_global"):
                            v0 = T.axis.spatial(T.int64(1), ax0)
                            v1 = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_fused_fused // T.int64(14) * T.int64(14) + ax1)
                            v2 = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_fused_fused % T.int64(14) * T.int64(4) + xx_1 * T.int64(2) + ax2)
                            v3 = T.axis.spatial(T.int64(128), ax3)
                            T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(conv2d_nhwc[v0, v1, v2, v3])
                            conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d10(lv31: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(160)), "float32"), B: T.Buffer((T.int64(80), T.int64(1), T.int64(1), T.int64(160)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(56), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(2), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(2), T.int64(5), T.int64(1), T.int64(1), T.int64(7)):
                    for ff_3_fused_init in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused // T.int64(2) + yy_1 + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(14) + xx_2_init * T.int64(7) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(80), nn_0_yy_0_xx_0_ff_0_fused % T.int64(2) * T.int64(40) + ff_1 * T.int64(40) + ff_2_init * T.int64(8) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(5), T.int64(1), T.int64(1), T.int64(2), T.int64(5), T.int64(1), T.int64(1), T.int64(32), T.int64(1), T.int64(1), T.int64(7)):
                    for ff_3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused // T.int64(2) + yy_1 + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(14) + xx_2 * T.int64(7) + xx_3)
                            v_ff = T.axis.spatial(T.int64(80), nn_0_yy_0_xx_0_ff_0_fused % T.int64(2) * T.int64(40) + ff_1 * T.int64(40) + ff_2 * T.int64(8) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(160), rc_0 * T.int64(32) + rc_1)
                            T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv31[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv31[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1), T.int64(14), T.int64(40)):
                    with T.sblock("conv2d_nhwc_global"):
                        v0 = T.axis.spatial(T.int64(1), ax0)
                        v1 = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused // T.int64(2) + ax1)
                        v2 = T.axis.spatial(T.int64(28), xx_1 * T.int64(14) + ax2)
                        v3 = T.axis.spatial(T.int64(80), nn_0_yy_0_xx_0_ff_0_fused % T.int64(2) * T.int64(40) + ax3)
                        T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                        T.writes(conv2d_nhwc[v0, v1, v2, v3])
                        conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d11(lv37: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32"), B: T.Buffer((T.int64(480), T.int64(1), T.int64(1), T.int64(80)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(480)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(480)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(56), annotations={"pragma_auto_unroll_max_step": 32, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(15)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(2), T.int64(7), T.int64(2), T.int64(1), T.int64(1), T.int64(4)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused // T.int64(4) * T.int64(2) + yy_1 * T.int64(2) + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(28) + xx_2_init * T.int64(4) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(480), nn_0_yy_0_xx_0_ff_0_fused % T.int64(4) * T.int64(120) + ff_1 * T.int64(8) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(10), T.int64(1), T.int64(2), T.int64(7), T.int64(2), T.int64(1), T.int64(1), T.int64(8), T.int64(1), T.int64(1), T.int64(4)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused // T.int64(4) * T.int64(2) + yy_1 * T.int64(2) + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(28) + xx_2 * T.int64(4) + xx_3)
                            v_ff = T.axis.spatial(T.int64(480), nn_0_yy_0_xx_0_ff_0_fused % T.int64(4) * T.int64(120) + ff_1 * T.int64(8) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(80), rc_0 * T.int64(8) + rc_1)
                            T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv37[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv37[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
            for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(2), T.int64(28), T.int64(120)):
                with T.sblock("conv2d_nhwc_global"):
                    v0 = T.axis.spatial(T.int64(1), ax0)
                    v1 = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused // T.int64(4) * T.int64(2) + ax1)
                    v2 = T.axis.spatial(T.int64(28), ax2)
                    v3 = T.axis.spatial(T.int64(480), nn_0_yy_0_xx_0_ff_0_fused % T.int64(4) * T.int64(120) + ax3)
                    T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                    T.writes(conv2d_nhwc[v0, v1, v2, v3])
                    conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d12(lv40: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(480)), "float32"), B: T.Buffer((T.int64(480), T.int64(5), T.int64(5), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(480)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused in T.parallel(T.int64(48), annotations={"pragma_auto_unroll_max_step": 32, "pragma_unroll_explicit": 1}):
            for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(7), T.int64(5), T.int64(1), T.int64(7), T.int64(1)):
                for ff_3_fused_init in T.vectorized(T.int64(8)):
                    with T.sblock("group_conv2d_nhwc_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                        v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused % T.int64(12) // T.int64(6) * T.int64(7) + yy_2_init * T.int64(7) + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused // T.int64(24) * T.int64(7) + xx_2_init + xx_3_init)
                        v_ff = T.axis.spatial(T.int64(480), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused % T.int64(24) // T.int64(12) * T.int64(240) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused % T.int64(6) * T.int64(40) + ff_2_init * T.int64(8) + ff_3_fused_init)
                        T.reads()
                        T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
            for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(5), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                for ff_3_fused in T.vectorized(T.int64(8)):
                    with T.sblock("group_conv2d_nhwc_update"):
                        v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                        v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused % T.int64(12) // T.int64(6) * T.int64(7) + yy_2 * T.int64(7) + yy_3)
                        v_xx = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused // T.int64(24) * T.int64(7) + xx_2 + xx_3)
                        v_ff = T.axis.spatial(T.int64(480), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused % T.int64(24) // T.int64(12) * T.int64(240) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused % T.int64(6) * T.int64(40) + ff_2 * T.int64(8) + ff_3_fused)
                        v_ry = T.axis.reduce(T.int64(5), ry_0 * T.int64(5) + ry_1)
                        v_rx = T.axis.reduce(T.int64(5), rx_0 + rx_1)
                        v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                        T.reads(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], lv40[v_nn, v_yy * T.int64(2) + v_ry - T.int64(2), v_xx * T.int64(2) + v_rx - T.int64(2), v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                        T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + T.if_then_else(T.int64(2) <= v_yy * T.int64(2) + v_ry and v_yy * T.int64(2) + v_ry < T.int64(30) and T.int64(2) <= v_xx * T.int64(2) + v_rx and v_xx * T.int64(2) + v_rx < T.int64(30), lv40[v_nn, v_yy * T.int64(2) + v_ry - T.int64(2), v_xx * T.int64(2) + v_rx - T.int64(2), v_ff + v_rc], T.float32(0.0)) * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d13(lv43: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(480)), "float32"), B: T.Buffer((T.int64(160), T.int64(1), T.int64(1), T.int64(480)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)))
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused in T.parallel(T.int64(2), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(7), T.int64(2), T.int64(40), T.int64(1), T.int64(1), T.int64(7)):
                for ff_3_fused_init in T.vectorized(T.int64(4)):
                    with T.sblock("conv2d_nhwc_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                        v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused * T.int64(7) + yy_2_init + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(14), xx_2_init * T.int64(7) + xx_3_init)
                        v_ff = T.axis.spatial(T.int64(160), ff_2_init * T.int64(4) + ff_3_fused_init)
                        T.reads()
                        T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
            for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(20), T.int64(1), T.int64(7), T.int64(2), T.int64(40), T.int64(1), T.int64(1), T.int64(24), T.int64(1), T.int64(1), T.int64(7)):
                for ff_3_fused in T.vectorized(T.int64(4)):
                    with T.sblock("conv2d_nhwc_update"):
                        v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                        v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused * T.int64(7) + yy_2 + yy_3)
                        v_xx = T.axis.spatial(T.int64(14), xx_2 * T.int64(7) + xx_3)
                        v_ff = T.axis.spatial(T.int64(160), ff_2 * T.int64(4) + ff_3_fused)
                        v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                        v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                        v_rc = T.axis.reduce(T.int64(480), rc_0 * T.int64(24) + rc_1)
                        T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv43[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                        T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv43[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
            for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(7), T.int64(14), T.int64(160)):
                with T.sblock("conv2d_nhwc_global"):
                    v0 = T.axis.spatial(T.int64(1), ax0)
                    v1 = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused * T.int64(7) + ax1)
                    v2, v3 = T.axis.remap("SS", [ax2, ax3])
                    T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                    T.writes(conv2d_nhwc[v0, v1, v2, v3])
                    conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d14(lv46: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32"), B: T.Buffer((T.int64(160), T.int64(3), T.int64(3), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(16), T.int64(16), T.int64(160)))
        group_conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)))
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused in T.parallel(T.int64(112)):
            for xx_1, ff_1 in T.grid(T.int64(1), T.int64(5)):
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(3), T.int64(16)):
                    for ax3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("pad_temp"):
                            v_i0 = T.axis.spatial(T.int64(1), ax0)
                            v_i1 = T.axis.spatial(T.int64(16), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused // T.int64(56) * T.int64(7) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused % T.int64(7) + ax1)
                            v_i2 = T.axis.spatial(T.int64(16), ax2)
                            v_i3 = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused % T.int64(56) // T.int64(7) * T.int64(20) + ff_1 * T.int64(4) + ax3_fused)
                            T.reads(lv46[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                            T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                            pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(15) and T.int64(1) <= v_i2 and v_i2 < T.int64(15), lv46[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(2)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused // T.int64(56) * T.int64(7) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused % T.int64(7) + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(14) + xx_2_init * T.int64(2) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused % T.int64(56) // T.int64(7) * T.int64(20) + ff_1 * T.int64(4) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(3), T.int64(3), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(2)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused // T.int64(56) * T.int64(7) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused % T.int64(7) + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(14) + xx_2 * T.int64(2) + xx_3)
                            v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused % T.int64(56) // T.int64(7) * T.int64(20) + ff_1 * T.int64(4) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(3), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(3), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                            T.reads(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(1), T.int64(14)):
                    for ax3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_global"):
                            v0 = T.axis.spatial(T.int64(1), ax0)
                            v1 = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused // T.int64(56) * T.int64(7) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused % T.int64(7) + ax1)
                            v2 = T.axis.spatial(T.int64(14), ax2)
                            v3 = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused_fused_fused % T.int64(56) // T.int64(7) * T.int64(20) + ff_1 * T.int64(4) + ax3_fused)
                            T.reads(group_conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(group_conv2d_nhwc[v0, v1, v2, v3])
                            group_conv2d_nhwc[v0, v1, v2, v3] = group_conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d15(lv49: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32"), B: T.Buffer((T.int64(640), T.int64(1), T.int64(1), T.int64(160)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(112), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(10)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init, ff_3_init in T.grid(T.int64(1), T.int64(2), T.int64(2), T.int64(4), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    with T.sblock("conv2d_nhwc_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                        v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(16) * T.int64(2) + yy_1 * T.int64(2) + yy_2_init + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(14) + xx_2_init * T.int64(7) + xx_3_init)
                        v_ff = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused % T.int64(16) * T.int64(40) + ff_1 * T.int64(4) + ff_2_init + ff_3_init)
                        T.reads()
                        T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3, ff_3 in T.grid(T.int64(1), T.int64(1), T.int64(160), T.int64(1), T.int64(2), T.int64(2), T.int64(4), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    with T.sblock("conv2d_nhwc_update"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                        v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(16) * T.int64(2) + yy_1 * T.int64(2) + yy_2 + yy_3)
                        v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(14) + xx_2 * T.int64(7) + xx_3)
                        v_ff = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused % T.int64(16) * T.int64(40) + ff_1 * T.int64(4) + ff_2 + ff_3)
                        v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                        v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                        v_rc = T.axis.reduce(T.int64(160), rc_0 + rc_1)
                        T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv49[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                        T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv49[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
            for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(2), T.int64(14), T.int64(40)):
                with T.sblock("conv2d_nhwc_global"):
                    v0 = T.axis.spatial(T.int64(1), ax0)
                    v1 = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(16) * T.int64(2) + ax1)
                    v2 = T.axis.spatial(T.int64(14), ax2)
                    v3 = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused % T.int64(16) * T.int64(40) + ax3)
                    T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                    T.writes(conv2d_nhwc[v0, v1, v2, v3])
                    conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d16(lv52: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)), "float32"), B: T.Buffer((T.int64(640), T.int64(3), T.int64(3), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(16), T.int64(16), T.int64(640)))
        group_conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused in T.parallel(T.int64(280), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(8)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(7), T.int64(1), T.int64(2), T.int64(1), T.int64(1), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(140) * T.int64(7) + yy_1 * T.int64(7) + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(140) // T.int64(10) + xx_1 + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(10) * T.int64(64) + ff_1 * T.int64(8) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0 in T.grid(T.int64(1), T.int64(3)):
                    for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(9), T.int64(1)):
                        for ax3_fused in T.vectorized(T.int64(8)):
                            with T.sblock("pad_temp"):
                                v_i0 = T.axis.spatial(T.int64(1), ax0)
                                v_i1 = T.axis.spatial(T.int64(16), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(140) * T.int64(7) + ax1)
                                v_i2 = T.axis.spatial(T.int64(16), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(140) // T.int64(10) + rx_0 + ax2)
                                v_i3 = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(10) * T.int64(64) + ff_1 * T.int64(8) + ax3_fused)
                                T.reads(lv52[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(15) and T.int64(1) <= v_i2 and v_i2 < T.int64(15), lv52[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
                    for rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(7), T.int64(1), T.int64(2), T.int64(3), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                        for ff_3_fused in T.vectorized(T.int64(4)):
                            with T.sblock("group_conv2d_nhwc_update"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                                v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(140) * T.int64(7) + yy_1 * T.int64(7) + yy_2 + yy_3)
                                v_xx = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(140) // T.int64(10) + xx_1 + xx_2 + xx_3)
                                v_ff = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(10) * T.int64(64) + ff_1 * T.int64(8) + ff_2 * T.int64(4) + ff_3_fused)
                                v_ry = T.axis.reduce(T.int64(3), ry_0 * T.int64(3) + ry_1)
                                v_rx = T.axis.reduce(T.int64(3), rx_0 + rx_1)
                                v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                                T.reads(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                                T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(1)):
                    for ax3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("group_conv2d_nhwc_global"):
                            v0 = T.axis.spatial(T.int64(1), ax0)
                            v1 = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(140) * T.int64(7) + ax1)
                            v2 = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(140) // T.int64(10) + ax2)
                            v3 = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(10) * T.int64(64) + ff_1 * T.int64(8) + ax3_fused)
                            T.reads(group_conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(group_conv2d_nhwc[v0, v1, v2, v3])
                            group_conv2d_nhwc[v0, v1, v2, v3] = group_conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d17(lv55: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)), "float32"), B: T.Buffer((T.int64(160), T.int64(1), T.int64(1), T.int64(640)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(35), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(2), T.int64(8)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(2), T.int64(7), T.int64(2), T.int64(1), T.int64(1), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(2)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(5) * T.int64(2) + yy_1 * T.int64(2) + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(7) + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused % T.int64(5) * T.int64(32) + ff_1 * T.int64(4) + ff_2_init * T.int64(2) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(160), T.int64(1), T.int64(2), T.int64(7), T.int64(2), T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(2)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(5) * T.int64(2) + yy_1 * T.int64(2) + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(7) + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused % T.int64(5) * T.int64(32) + ff_1 * T.int64(4) + ff_2 * T.int64(2) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(640), rc_0 * T.int64(4) + rc_1)
                            T.reads(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], lv55[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + lv55[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d18(lv76: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)), "float32"), B: T.Buffer((T.int64(640), T.int64(5), T.int64(5), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(18), T.int64(18), T.int64(640)))
        group_conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused in T.parallel(T.int64(112), annotations={"pragma_auto_unroll_max_step": 8, "pragma_unroll_explicit": 1}):
            for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(6), T.int64(18), T.int64(40)):
                with T.sblock("pad_temp"):
                    v_i0 = T.axis.spatial(T.int64(1), ax0)
                    v_i1 = T.axis.spatial(T.int64(18), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(16) * T.int64(2) + ax1)
                    v_i2 = T.axis.spatial(T.int64(18), ax2)
                    v_i3 = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(16) * T.int64(40) + ax3)
                    T.reads(lv76[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                    T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                    pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(16) and T.int64(2) <= v_i2 and v_i2 < T.int64(16), lv76[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(2), T.int64(10)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init, ff_3_init in T.grid(T.int64(1), T.int64(2), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    with T.sblock("group_conv2d_nhwc_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                        v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(16) * T.int64(2) + yy_1 * T.int64(2) + yy_2_init + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(7) + xx_2_init * T.int64(7) + xx_3_init)
                        v_ff = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(16) * T.int64(40) + ff_1 * T.int64(4) + ff_2_init + ff_3_init)
                        T.reads()
                        T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3, ff_3 in T.grid(T.int64(5), T.int64(5), T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    with T.sblock("group_conv2d_nhwc_update"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                        v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(16) * T.int64(2) + yy_1 * T.int64(2) + yy_2 + yy_3)
                        v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(7) + xx_2 * T.int64(7) + xx_3)
                        v_ff = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(16) * T.int64(40) + ff_1 * T.int64(4) + ff_2 + ff_3)
                        v_ry = T.axis.reduce(T.int64(5), ry_0 + ry_1)
                        v_rx = T.axis.reduce(T.int64(5), rx_0 + rx_1)
                        v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                        T.reads(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                        T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(2), T.int64(7)):
                    for ax3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_global"):
                            v0 = T.axis.spatial(T.int64(1), ax0)
                            v1 = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(16) * T.int64(2) + ax1)
                            v2 = T.axis.spatial(T.int64(14), xx_1 * T.int64(7) + ax2)
                            v3 = T.axis.spatial(T.int64(640), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(16) * T.int64(40) + ff_1 * T.int64(4) + ax3_fused)
                            T.reads(group_conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(group_conv2d_nhwc[v0, v1, v2, v3])
                            group_conv2d_nhwc[v0, v1, v2, v3] = group_conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d19(lv103: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32"), B: T.Buffer((T.int64(320), T.int64(1), T.int64(1), T.int64(160)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(320)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(320)))
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused in T.parallel(T.int64(56), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for xx_1, ff_1 in T.grid(T.int64(1), T.int64(5)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(7), T.int64(4), T.int64(1), T.int64(1), T.int64(2)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused // T.int64(8) * T.int64(2) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(2) + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(14) + xx_2_init * T.int64(2) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(320), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(8) // T.int64(2) * T.int64(80) + ff_1 * T.int64(16) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(32), T.int64(1), T.int64(1), T.int64(7), T.int64(4), T.int64(1), T.int64(1), T.int64(5), T.int64(1), T.int64(1), T.int64(2)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused // T.int64(8) * T.int64(2) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(2) + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(14) + xx_2 * T.int64(2) + xx_3)
                            v_ff = T.axis.spatial(T.int64(320), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(8) // T.int64(2) * T.int64(80) + ff_1 * T.int64(16) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(160), rc_0 * T.int64(5) + rc_1)
                            T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv103[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv103[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(1), T.int64(14)):
                    for ax3_fused in T.vectorized(T.int64(16)):
                        with T.sblock("conv2d_nhwc_global"):
                            v0 = T.axis.spatial(T.int64(1), ax0)
                            v1 = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused // T.int64(8) * T.int64(2) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(2) + ax1)
                            v2 = T.axis.spatial(T.int64(14), ax2)
                            v3 = T.axis.spatial(T.int64(320), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(8) // T.int64(2) * T.int64(80) + ff_1 * T.int64(16) + ax3_fused)
                            T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(conv2d_nhwc[v0, v1, v2, v3])
                            conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d2(lv7: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(128)), "float32"), B: T.Buffer((T.int64(48), T.int64(1), T.int64(1), T.int64(128)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(48)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(56), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(2), T.int64(1), T.int64(3)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(7), T.int64(4), T.int64(1), T.int64(1), T.int64(2), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused // T.int64(28) * T.int64(28) + yy_1 * T.int64(14) + yy_2_init * T.int64(2) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused % T.int64(28) // T.int64(2) * T.int64(4) + xx_1 * T.int64(4) + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(48), nn_0_yy_0_xx_0_ff_0_fused % T.int64(2) * T.int64(24) + ff_1 * T.int64(8) + ff_2_init * T.int64(8) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(16), T.int64(1), T.int64(7), T.int64(4), T.int64(1), T.int64(1), T.int64(1), T.int64(8), T.int64(1), T.int64(2), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused // T.int64(28) * T.int64(28) + yy_1 * T.int64(14) + yy_2 * T.int64(2) + yy_3)
                            v_xx = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused % T.int64(28) // T.int64(2) * T.int64(4) + xx_1 * T.int64(4) + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(48), nn_0_yy_0_xx_0_ff_0_fused % T.int64(2) * T.int64(24) + ff_1 * T.int64(8) + ff_2 * T.int64(8) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(128), rc_0 * T.int64(8) + rc_1)
                            T.reads(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], lv7[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + lv7[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d20(lv106: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(320)), "float32"), B: T.Buffer((T.int64(160), T.int64(1), T.int64(1), T.int64(320)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(56), annotations={"pragma_auto_unroll_max_step": 32, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(14), T.int64(2), T.int64(1), T.int64(1), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(20)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(4) + yy_1 + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(14) + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused % T.int64(4) * T.int64(40) + ff_1 * T.int64(40) + ff_2_init * T.int64(20) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(40), T.int64(1), T.int64(1), T.int64(14), T.int64(2), T.int64(1), T.int64(1), T.int64(8), T.int64(1), T.int64(1), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(20)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(4) + yy_1 + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(14), xx_1 * T.int64(14) + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused % T.int64(4) * T.int64(40) + ff_1 * T.int64(40) + ff_2 * T.int64(20) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(320), rc_0 * T.int64(8) + rc_1)
                            T.reads(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], lv106[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + lv106[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d21(lv118: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32"), B: T.Buffer((T.int64(160), T.int64(5), T.int64(5), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(18), T.int64(18), T.int64(160)))
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused_fused in T.parallel(T.int64(560)):
            for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(2)):
                for ff_3_fused_init in T.vectorized(T.int64(4)):
                    with T.sblock("group_conv2d_nhwc_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                        v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused_fused // T.int64(40) + yy_2_init + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(14), xx_2_init * T.int64(2) + xx_3_init)
                        v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused_fused % T.int64(40) * T.int64(4) + ff_2_init * T.int64(4) + ff_3_fused_init)
                        T.reads()
                        T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
            for ry_0 in range(T.int64(5)):
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(1), T.int64(18)):
                    for ax3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("pad_temp"):
                            v_i0 = T.axis.spatial(T.int64(1), ax0)
                            v_i1 = T.axis.spatial(T.int64(18), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused_fused // T.int64(40) + ry_0 + ax1)
                            v_i2 = T.axis.spatial(T.int64(18), ax2)
                            v_i3 = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused_fused % T.int64(40) * T.int64(4) + ax3_fused)
                            T.reads(lv118[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                            T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                            pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(16) and T.int64(2) <= v_i2 and v_i2 < T.int64(16), lv118[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
                for rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(2)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused_fused // T.int64(40) + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(14), xx_2 * T.int64(2) + xx_3)
                            v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused_fused % T.int64(40) * T.int64(4) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(5), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(5), rx_0 * T.int64(5) + rx_1)
                            v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                            T.reads(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d22(lv121: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32"), B: T.Buffer((T.int64(960), T.int64(1), T.int64(1), T.int64(160)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(960)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(960)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(420), annotations={"pragma_auto_unroll_max_step": 8, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(4)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(2)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(14), yy_1 * T.int64(14) + yy_2_init * T.int64(2) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(60) * T.int64(2) + xx_1 * T.int64(2) + xx_2_init * T.int64(2) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(960), nn_0_yy_0_xx_0_ff_0_fused % T.int64(60) * T.int64(16) + ff_1 * T.int64(4) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(160), T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(2)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(14), yy_1 * T.int64(14) + yy_2 * T.int64(2) + yy_3)
                            v_xx = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(60) * T.int64(2) + xx_1 * T.int64(2) + xx_2 * T.int64(2) + xx_3)
                            v_ff = T.axis.spatial(T.int64(960), nn_0_yy_0_xx_0_ff_0_fused % T.int64(60) * T.int64(16) + ff_1 * T.int64(4) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(160), rc_0 + rc_1)
                            T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv121[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv121[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
            for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(14), T.int64(2)):
                for ax3_fused in T.vectorized(T.int64(16)):
                    with T.sblock("conv2d_nhwc_global"):
                        v0, v1 = T.axis.remap("SS", [ax0, ax1])
                        v2 = T.axis.spatial(T.int64(14), nn_0_yy_0_xx_0_ff_0_fused // T.int64(60) * T.int64(2) + ax2)
                        v3 = T.axis.spatial(T.int64(960), nn_0_yy_0_xx_0_ff_0_fused % T.int64(60) * T.int64(16) + ax3_fused)
                        T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                        T.writes(conv2d_nhwc[v0, v1, v2, v3])
                        conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d23(lv124: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(960)), "float32"), B: T.Buffer((T.int64(960), T.int64(5), T.int64(5), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(960)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(18), T.int64(18), T.int64(960)))
        group_conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(960)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused_fused in T.parallel(T.int64(96)):
            for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(17), T.int64(17)):
                for ax3_fused in T.vectorized(T.int64(10)):
                    with T.sblock("pad_temp"):
                        v_i0 = T.axis.spatial(T.int64(1), ax0)
                        v_i1 = T.axis.spatial(T.int64(18), ax1)
                        v_i2 = T.axis.spatial(T.int64(18), ax2)
                        v_i3 = T.axis.spatial(T.int64(960), nn_0_yy_0_xx_0_ff_0_fused_fused_fused * T.int64(10) + ax3_fused)
                        T.reads(lv124[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                        T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                        pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(16) and T.int64(2) <= v_i2 and v_i2 < T.int64(16), lv124[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(5)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init, ff_3_init in T.grid(T.int64(1), T.int64(7), T.int64(7), T.int64(2), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                    with T.sblock("group_conv2d_nhwc_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                        v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2_init + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2_init + xx_3_init)
                        v_ff = T.axis.spatial(T.int64(960), nn_0_yy_0_xx_0_ff_0_fused_fused_fused * T.int64(10) + ff_1 * T.int64(2) + ff_2_init + ff_3_init)
                        T.reads()
                        T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3, ff_3 in T.grid(T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(7), T.int64(2), T.int64(1), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                    with T.sblock("group_conv2d_nhwc_update"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                        v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2 + yy_3)
                        v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2 + xx_3)
                        v_ff = T.axis.spatial(T.int64(960), nn_0_yy_0_xx_0_ff_0_fused_fused_fused * T.int64(10) + ff_1 * T.int64(2) + ff_2 + ff_3)
                        v_ry = T.axis.reduce(T.int64(5), ry_0 + ry_1)
                        v_rx = T.axis.reduce(T.int64(5), rx_0 * T.int64(5) + rx_1)
                        v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                        T.reads(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                        T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(7)):
                    for ax3_fused in T.vectorized(T.int64(2)):
                        with T.sblock("group_conv2d_nhwc_global"):
                            v0, v1, v2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                            v3 = T.axis.spatial(T.int64(960), nn_0_yy_0_xx_0_ff_0_fused_fused_fused * T.int64(10) + ff_1 * T.int64(2) + ax3_fused)
                            T.reads(group_conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(group_conv2d_nhwc[v0, v1, v2, v3])
                            group_conv2d_nhwc[v0, v1, v2, v3] = group_conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d24(lv127: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(960)), "float32"), B: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(960)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(960)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(7), T.int64(7), T.int64(960)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv127[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv127[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(1), T.int64(7), T.int64(7), T.int64(256), T.int64(1), T.int64(1), T.int64(960)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d25(lv130: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), B: T.Buffer((T.int64(256), T.int64(5), T.int64(5), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(11), T.int64(11), T.int64(256)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(11), T.int64(11), T.int64(256)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv130[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(9) and T.int64(2) <= v_i2 and v_i2 < T.int64(9), lv130[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(1), T.int64(7), T.int64(7), T.int64(256), T.int64(5), T.int64(5), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d26(lv133: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), B: T.Buffer((T.int64(1024), T.int64(1), T.int64(1), T.int64(256)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused in T.parallel(T.int64(224), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for ff_1 in range(T.int64(8)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), yy_2_init * T.int64(7) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(7) + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused // T.int64(7) * T.int64(32) + ff_1 * T.int64(4) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(256), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), yy_2 * T.int64(7) + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(7) + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused // T.int64(7) * T.int64(32) + ff_1 * T.int64(4) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(256), rc_0 + rc_1)
                            T.reads(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], lv133[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + lv133[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d27(lv136: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32"), B: T.Buffer((T.int64(1024), T.int64(5), T.int64(5), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(11), T.int64(11), T.int64(1024)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused in T.parallel(T.int64(32)):
            for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(11), T.int64(11)):
                for ax3_fused in T.vectorized(T.int64(32)):
                    with T.sblock("pad_temp"):
                        v_i0, v_i1, v_i2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                        v_i3 = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused_fused * T.int64(32) + ax3_fused)
                        T.reads(lv136[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                        T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                        pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(9) and T.int64(2) <= v_i2 and v_i2 < T.int64(9), lv136[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(7), T.int64(1), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(16), T.int64(1), T.int64(1), T.int64(7)):
                    for ff_3_fused_init in T.vectorized(T.int64(2)):
                        with T.sblock("group_conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2_init * T.int64(7) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused_fused * T.int64(32) + ff_1 * T.int64(32) + ff_2_init * T.int64(2) + ff_3_fused_init)
                            T.reads()
                            T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(16), T.int64(5), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(7)):
                    for ff_3_fused in T.vectorized(T.int64(2)):
                        with T.sblock("group_conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2 * T.int64(7) + xx_3)
                            v_ff = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused_fused * T.int64(32) + ff_1 * T.int64(32) + ff_2 * T.int64(2) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(5), ry_0 * T.int64(5) + ry_1)
                            v_rx = T.axis.reduce(T.int64(5), rx_0 * T.int64(5) + rx_1)
                            v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                            T.reads(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d28(lv139: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32"), B: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(1024)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(7), T.int64(7), T.int64(1024)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv139[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv139[v_i0, v_i1, v_i2, v_i3]
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(1), T.int64(7), T.int64(7), T.int64(256), T.int64(1), T.int64(1), T.int64(1024)):
            with T.sblock("conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d29(lv142: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), B: T.Buffer((T.int64(256), T.int64(3), T.int64(3), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(9), T.int64(9), T.int64(256)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(9), T.int64(9), T.int64(256)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv142[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(8) and T.int64(1) <= v_i2 and v_i2 < T.int64(8), lv142[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn, yy, xx, ff, ry, rx, rc in T.grid(T.int64(1), T.int64(7), T.int64(7), T.int64(256), T.int64(3), T.int64(3), T.int64(1)):
            with T.sblock("group_conv2d_nhwc"):
                v_nn, v_yy, v_xx, v_ff, v_ry, v_rx, v_rc = T.axis.remap("SSSSRRR", [nn, yy, xx, ff, ry, rx, rc])
                T.reads(pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                with T.init():
                    group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d3(lv10: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(48)), "float32"), B: T.Buffer((T.int64(48), T.int64(3), T.int64(3), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(48)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(58), T.int64(58), T.int64(48)))
        for i0_i1_fused in T.parallel(T.int64(58)):
            for i2, i3 in T.grid(T.int64(58), T.int64(48)):
                with T.sblock("pad_temp"):
                    v_i0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_i1, v_i2, v_i3 = T.axis.remap("SSS", [i0_i1_fused, i2, i3])
                    T.reads(lv10[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                    T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                    pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(57) and T.int64(1) <= v_i2 and v_i2 < T.int64(57), lv10[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused in T.parallel(T.int64(224), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for ff_1 in range(T.int64(3)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init, ff_3_init in T.grid(T.int64(1), T.int64(1), T.int64(2), T.int64(8), T.int64(1), T.int64(7), T.int64(2), T.int64(1)):
                    with T.sblock("group_conv2d_nhwc_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                        v_yy = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused // T.int64(28) * T.int64(7) + yy_2_init * T.int64(7) + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(28) // T.int64(14) * T.int64(28) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(7) * T.int64(4) + xx_2_init * T.int64(2) + xx_3_init)
                        v_ff = T.axis.spatial(T.int64(48), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(14) // T.int64(7) * T.int64(24) + ff_1 * T.int64(8) + ff_2_init + ff_3_init)
                        T.reads()
                        T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3, ff_3 in T.grid(T.int64(3), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(8), T.int64(1), T.int64(3), T.int64(1), T.int64(1), T.int64(7), T.int64(2), T.int64(1)):
                    with T.sblock("group_conv2d_nhwc_update"):
                        v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                        v_yy = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused // T.int64(28) * T.int64(7) + yy_2 * T.int64(7) + yy_3)
                        v_xx = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(28) // T.int64(14) * T.int64(28) + nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(7) * T.int64(4) + xx_2 * T.int64(2) + xx_3)
                        v_ff = T.axis.spatial(T.int64(48), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(14) // T.int64(7) * T.int64(24) + ff_1 * T.int64(8) + ff_2 + ff_3)
                        v_ry = T.axis.reduce(T.int64(3), ry_0 + ry_1)
                        v_rx = T.axis.reduce(T.int64(3), rx_0 * T.int64(3) + rx_1)
                        v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                        T.reads(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                        T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d30(lv184: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), B: T.Buffer((T.int64(512), T.int64(1), T.int64(1), T.int64(256)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)))
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused in T.parallel(T.int64(112), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for ff_1 in range(T.int64(4)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), yy_2_init * T.int64(7) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(7) + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused // T.int64(7) * T.int64(32) + ff_1 * T.int64(8) + ff_2_init * T.int64(8) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(32), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(8), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), yy_2 * T.int64(7) + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(7) + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused // T.int64(7) * T.int64(32) + ff_1 * T.int64(8) + ff_2 * T.int64(8) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(256), rc_0 * T.int64(8) + rc_1)
                            T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv184[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv184[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(1)):
                    for ax3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_global"):
                            v0, v1 = T.axis.remap("SS", [ax0, ax1])
                            v2 = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused % T.int64(7) + ax2)
                            v3 = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_fused // T.int64(7) * T.int64(32) + ff_1 * T.int64(8) + ax3_fused)
                            T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(conv2d_nhwc[v0, v1, v2, v3])
                            conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d31(lv187: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)), "float32"), B: T.Buffer((T.int64(512), T.int64(5), T.int64(5), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(11), T.int64(11), T.int64(512)))
        group_conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused in T.parallel(T.int64(2), annotations={"pragma_auto_unroll_max_step": 32, "pragma_unroll_explicit": 1}):
            for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(11), T.int64(11), T.int64(256)):
                with T.sblock("pad_temp"):
                    v_i0, v_i1, v_i2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                    v_i3 = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_fused_fused * T.int64(256) + ax3)
                    T.reads(lv187[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                    T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                    pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(9) and T.int64(2) <= v_i2 and v_i2 < T.int64(9), lv187[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(7), T.int64(32)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2_init * T.int64(7) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), xx_1 + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_fused_fused * T.int64(256) + ff_1 * T.int64(8) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2 * T.int64(7) + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), xx_1 + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_fused_fused * T.int64(256) + ff_1 * T.int64(8) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(5), ry_0 * T.int64(5) + ry_1)
                            v_rx = T.axis.reduce(T.int64(5), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                            T.reads(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(1)):
                    for ax3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("group_conv2d_nhwc_global"):
                            v0, v1 = T.axis.remap("SS", [ax0, ax1])
                            v2 = T.axis.spatial(T.int64(7), xx_1 + ax2)
                            v3 = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_fused_fused * T.int64(256) + ff_1 * T.int64(8) + ax3_fused)
                            T.reads(group_conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(group_conv2d_nhwc[v0, v1, v2, v3])
                            group_conv2d_nhwc[v0, v1, v2, v3] = group_conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d32(lv190: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)), "float32"), B: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(512)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(224), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused // T.int64(32) + xx_1 + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused % T.int64(32) * T.int64(8) + ff_1 * T.int64(8) + ff_2_init * T.int64(8) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(256), T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(1), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused // T.int64(32) + xx_1 + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused % T.int64(32) * T.int64(8) + ff_1 * T.int64(8) + ff_2 * T.int64(8) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(512), rc_0 * T.int64(2) + rc_1)
                            T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv190[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv190[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
            for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(1)):
                for ax3_fused in T.vectorized(T.int64(8)):
                    with T.sblock("conv2d_nhwc_global"):
                        v0, v1 = T.axis.remap("SS", [ax0, ax1])
                        v2 = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused // T.int64(32) + ax2)
                        v3 = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused % T.int64(32) * T.int64(8) + ax3_fused)
                        T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                        T.writes(conv2d_nhwc[v0, v1, v2, v3])
                        conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d4(lv13: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(48)), "float32"), B: T.Buffer((T.int64(192), T.int64(1), T.int64(1), T.int64(48)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(192)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(192)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(48), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(2)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(7), T.int64(14), T.int64(1), T.int64(1), T.int64(2), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(32)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused // T.int64(12) * T.int64(14) + yy_1 * T.int64(14) + yy_2_init * T.int64(2) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused % T.int64(12) // T.int64(3) * T.int64(14) + xx_1 * T.int64(14) + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(192), nn_0_yy_0_xx_0_ff_0_fused % T.int64(3) * T.int64(64) + ff_1 * T.int64(32) + ff_2_init * T.int64(32) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(7), T.int64(14), T.int64(1), T.int64(1), T.int64(1), T.int64(12), T.int64(1), T.int64(2), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(32)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused // T.int64(12) * T.int64(14) + yy_1 * T.int64(14) + yy_2 * T.int64(2) + yy_3)
                            v_xx = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused % T.int64(12) // T.int64(3) * T.int64(14) + xx_1 * T.int64(14) + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(192), nn_0_yy_0_xx_0_ff_0_fused % T.int64(3) * T.int64(64) + ff_1 * T.int64(32) + ff_2 * T.int64(32) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(48), rc_0 * T.int64(12) + rc_1)
                            T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv13[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv13[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(14), T.int64(14)):
                    for ax3_fused in T.vectorized(T.int64(32)):
                        with T.sblock("conv2d_nhwc_global"):
                            v0 = T.axis.spatial(T.int64(1), ax0)
                            v1 = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused // T.int64(12) * T.int64(14) + ax1)
                            v2 = T.axis.spatial(T.int64(56), nn_0_yy_0_xx_0_ff_0_fused % T.int64(12) // T.int64(3) * T.int64(14) + ax2)
                            v3 = T.axis.spatial(T.int64(192), nn_0_yy_0_xx_0_ff_0_fused % T.int64(3) * T.int64(64) + ff_1 * T.int64(32) + ax3_fused)
                            T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(conv2d_nhwc[v0, v1, v2, v3])
                            conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d5(lv16: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(192)), "float32"), B: T.Buffer((T.int64(192), T.int64(5), T.int64(5), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(192)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(60), T.int64(60), T.int64(192)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused in T.parallel(T.int64(48), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1 in T.grid(T.int64(1), T.int64(1), T.int64(2)):
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(17), T.int64(31)):
                    for ax3_fused in T.vectorized(T.int64(16)):
                        with T.sblock("pad_temp"):
                            v_i0 = T.axis.spatial(T.int64(1), ax0)
                            v_i1 = T.axis.spatial(T.int64(60), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(12) * T.int64(14) + ax1)
                            v_i2 = T.axis.spatial(T.int64(60), xx_1 * T.int64(28) + ax2)
                            v_i3 = T.axis.spatial(T.int64(192), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(12) * T.int64(16) + ax3_fused)
                            T.reads(lv16[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                            T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                            pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(58) and T.int64(2) <= v_i2 and v_i2 < T.int64(58), lv16[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
                for ff_1 in range(T.int64(1)):
                    for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(14), T.int64(4), T.int64(1), T.int64(7), T.int64(1)):
                        for ff_3_fused_init in T.vectorized(T.int64(4)):
                            with T.sblock("group_conv2d_nhwc_init"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                                v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(12) * T.int64(7) + yy_1 * T.int64(7) + yy_2_init * T.int64(7) + yy_3_init)
                                v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(14) + xx_2_init + xx_3_init)
                                v_ff = T.axis.spatial(T.int64(192), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(12) * T.int64(16) + ff_1 * T.int64(16) + ff_2_init * T.int64(4) + ff_3_fused_init)
                                T.reads()
                                T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                    for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(14), T.int64(4), T.int64(5), T.int64(5), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                        for ff_3_fused in T.vectorized(T.int64(4)):
                            with T.sblock("group_conv2d_nhwc_update"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                                v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(12) * T.int64(7) + yy_1 * T.int64(7) + yy_2 * T.int64(7) + yy_3)
                                v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(14) + xx_2 + xx_3)
                                v_ff = T.axis.spatial(T.int64(192), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(12) * T.int64(16) + ff_1 * T.int64(16) + ff_2 * T.int64(4) + ff_3_fused)
                                v_ry = T.axis.reduce(T.int64(5), ry_0 * T.int64(5) + ry_1)
                                v_rx = T.axis.reduce(T.int64(5), rx_0 * T.int64(5) + rx_1)
                                v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                                T.reads(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                                T.writes(group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d6(lv19: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(192)), "float32"), B: T.Buffer((T.int64(80), T.int64(1), T.int64(1), T.int64(192)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused in T.parallel(T.int64(280), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for xx_1, ff_1 in T.grid(T.int64(2), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(1), T.int64(1), T.int64(7)):
                    for ff_3_fused_init in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(28) + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(14) + xx_2_init * T.int64(7) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(80), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused // T.int64(28) * T.int64(8) + ff_1 * T.int64(8) + ff_2_init * T.int64(8) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(32), T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(1), T.int64(1), T.int64(6), T.int64(1), T.int64(1), T.int64(7)):
                    for ff_3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(28) + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(14) + xx_2 * T.int64(7) + xx_3)
                            v_ff = T.axis.spatial(T.int64(80), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused // T.int64(28) * T.int64(8) + ff_1 * T.int64(8) + ff_2 * T.int64(8) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(192), rc_0 * T.int64(6) + rc_1)
                            T.reads(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff], lv19[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc[v_nn, v_yy, v_xx, v_ff] + lv19[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]

    @T.prim_func(private=True)
    def conv2d7(lv22: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32"), B: T.Buffer((T.int64(80), T.int64(3), T.int64(3), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(30), T.int64(30), T.int64(80)))
        group_conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)))
        for nn_0_yy_0_xx_0_fused_fused in T.parallel(T.int64(49), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for ff_0 in range(T.int64(40)):
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(6), T.int64(6)):
                    for ax3_fused in T.vectorized(T.int64(2)):
                        with T.sblock("pad_temp"):
                            v_i0 = T.axis.spatial(T.int64(1), ax0)
                            v_i1 = T.axis.spatial(T.int64(30), nn_0_yy_0_xx_0_fused_fused // T.int64(7) * T.int64(4) + ax1)
                            v_i2 = T.axis.spatial(T.int64(30), nn_0_yy_0_xx_0_fused_fused % T.int64(7) * T.int64(4) + ax2)
                            v_i3 = T.axis.spatial(T.int64(80), ff_0 * T.int64(2) + ax3_fused)
                            T.reads(lv22[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                            T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                            pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(29) and T.int64(1) <= v_i2 and v_i2 < T.int64(29), lv22[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
                for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(4), T.int64(2), T.int64(1)):
                    for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                        for ff_3_fused_init in T.vectorized(T.int64(2)):
                            with T.sblock("group_conv2d_nhwc_init"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                                v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_fused_fused // T.int64(7) * T.int64(4) + yy_1 + yy_2_init + yy_3_init)
                                v_xx = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_fused_fused % T.int64(7) * T.int64(4) + xx_1 * T.int64(2) + xx_2_init + xx_3_init)
                                v_ff = T.axis.spatial(T.int64(80), ff_0 * T.int64(2) + ff_1 * T.int64(2) + ff_2_init * T.int64(2) + ff_3_fused_init)
                                T.reads()
                                T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                    for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(3), T.int64(3), T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                        for ff_3_fused in T.vectorized(T.int64(2)):
                            with T.sblock("group_conv2d_nhwc_update"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                                v_yy = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_fused_fused // T.int64(7) * T.int64(4) + yy_1 + yy_2 + yy_3)
                                v_xx = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_fused_fused % T.int64(7) * T.int64(4) + xx_1 * T.int64(2) + xx_2 + xx_3)
                                v_ff = T.axis.spatial(T.int64(80), ff_0 * T.int64(2) + ff_1 * T.int64(2) + ff_2 * T.int64(2) + ff_3_fused)
                                v_ry = T.axis.reduce(T.int64(3), ry_0 + ry_1)
                                v_rx = T.axis.reduce(T.int64(3), rx_0 + rx_1)
                                v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                                T.reads(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                                T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                    for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(1), T.int64(2)):
                        for ax3_fused in T.vectorized(T.int64(2)):
                            with T.sblock("group_conv2d_nhwc_global"):
                                v0 = T.axis.spatial(T.int64(1), ax0)
                                v1 = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_fused_fused // T.int64(7) * T.int64(4) + yy_1 + ax1)
                                v2 = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_fused_fused % T.int64(7) * T.int64(4) + xx_1 * T.int64(2) + ax2)
                                v3 = T.axis.spatial(T.int64(80), ff_0 * T.int64(2) + ax3_fused)
                                T.reads(group_conv2d_nhwc_global[v0, v1, v2, v3])
                                T.writes(group_conv2d_nhwc[v0, v1, v2, v3])
                                group_conv2d_nhwc[v0, v1, v2, v3] = group_conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d8(lv25: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32"), B: T.Buffer((T.int64(160), T.int64(1), T.int64(1), T.int64(80)), "float32"), conv2d_nhwc: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(160)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(160)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(140), annotations={"pragma_auto_unroll_max_step": 8, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(4), T.int64(2), T.int64(2)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init, ff_3_init in T.grid(T.int64(1), T.int64(7), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(2), T.int64(1)):
                    with T.sblock("conv2d_nhwc_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                        v_yy = T.axis.spatial(T.int64(28), yy_1 * T.int64(7) + yy_2_init + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused // T.int64(20) * T.int64(4) + xx_1 * T.int64(2) + xx_2_init * T.int64(2) + xx_3_init)
                        v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused % T.int64(20) * T.int64(8) + ff_1 * T.int64(4) + ff_2_init + ff_3_init)
                        T.reads()
                        T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3, ff_3 in T.grid(T.int64(1), T.int64(1), T.int64(40), T.int64(1), T.int64(7), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(1), T.int64(2), T.int64(1)):
                    with T.sblock("conv2d_nhwc_update"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                        v_yy = T.axis.spatial(T.int64(28), yy_1 * T.int64(7) + yy_2 + yy_3)
                        v_xx = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused // T.int64(20) * T.int64(4) + xx_1 * T.int64(2) + xx_2 * T.int64(2) + xx_3)
                        v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused % T.int64(20) * T.int64(8) + ff_1 * T.int64(4) + ff_2 + ff_3)
                        v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                        v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                        v_rc = T.axis.reduce(T.int64(80), rc_0 * T.int64(2) + rc_1)
                        T.reads(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv25[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], B[v_ff, v_ry, v_rx, v_rc])
                        T.writes(conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + lv25[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * B[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(2)):
                    for ax3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_global"):
                            v0 = T.axis.spatial(T.int64(1), ax0)
                            v1 = T.axis.spatial(T.int64(28), yy_1 * T.int64(7) + ax1)
                            v2 = T.axis.spatial(T.int64(28), nn_0_yy_0_xx_0_ff_0_fused // T.int64(20) * T.int64(4) + xx_1 * T.int64(2) + ax2)
                            v3 = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused % T.int64(20) * T.int64(8) + ff_1 * T.int64(4) + ax3_fused)
                            T.reads(conv2d_nhwc_global[v0, v1, v2, v3])
                            T.writes(conv2d_nhwc[v0, v1, v2, v3])
                            conv2d_nhwc[v0, v1, v2, v3] = conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def conv2d9(lv28: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(160)), "float32"), B: T.Buffer((T.int64(160), T.int64(3), T.int64(3), T.int64(1)), "float32"), group_conv2d_nhwc: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(160)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        group_conv2d_nhwc_global = T.sblock_alloc_buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(160)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(10), annotations={"pragma_auto_unroll_max_step": 8, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(2), T.int64(7), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(7), T.int64(1), T.int64(4), T.int64(1), T.int64(2), T.int64(4)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(28), yy_1 * T.int64(14) + yy_2_init * T.int64(2) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(4) + xx_2_init * T.int64(4) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused * T.int64(16) + ff_1 * T.int64(16) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1), T.int64(4), T.int64(3), T.int64(3), T.int64(1), T.int64(1), T.int64(2), T.int64(4)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(28), yy_1 * T.int64(14) + yy_2 * T.int64(2) + yy_3)
                            v_xx = T.axis.spatial(T.int64(28), xx_1 * T.int64(4) + xx_2 * T.int64(4) + xx_3)
                            v_ff = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused * T.int64(16) + ff_1 * T.int64(16) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(3), ry_0 * T.int64(3) + ry_1)
                            v_rx = T.axis.reduce(T.int64(3), rx_0 * T.int64(3) + rx_1)
                            v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                            T.reads(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff], lv28[v_nn, v_yy + v_ry - T.int64(1), v_xx + v_rx - T.int64(1), v_ff + v_rc], B[v_ff, v_ry, v_rx, v_rc])
                            T.writes(group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_global[v_nn, v_yy, v_xx, v_ff] + T.if_then_else(T.int64(1) <= v_yy + v_ry and v_yy + v_ry < T.int64(29) and T.int64(1) <= v_xx + v_rx and v_xx + v_rx < T.int64(29), lv28[v_nn, v_yy + v_ry - T.int64(1), v_xx + v_rx - T.int64(1), v_ff + v_rc], T.float32(0.0)) * B[v_ff, v_ry, v_rx, v_rc]
            for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(28), T.int64(28)):
                for ax3_fused in T.vectorized(T.int64(16)):
                    with T.sblock("group_conv2d_nhwc_global"):
                        v0, v1, v2 = T.axis.remap("SSS", [ax0, ax1, ax2])
                        v3 = T.axis.spatial(T.int64(160), nn_0_yy_0_xx_0_ff_0_fused * T.int64(16) + ax3_fused)
                        T.reads(group_conv2d_nhwc_global[v0, v1, v2, v3])
                        T.writes(group_conv2d_nhwc[v0, v1, v2, v3])
                        group_conv2d_nhwc[v0, v1, v2, v3] = group_conv2d_nhwc_global[v0, v1, v2, v3]

    @T.prim_func(private=True)
    def fused_conv2d25_add20(lv193: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(256), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(256)), "float32"), T_add_intermediate: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(11), T.int64(11), T.int64(256)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused in T.parallel(T.int64(112), annotations={"pragma_auto_unroll_max_step": 8, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(7)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("group_conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(16) + yy_1 + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2_init * T.int64(7) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(16) * T.int64(16) + ff_1 * T.int64(16) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0 in range(T.int64(5)):
                    for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(1), T.int64(11)):
                        for ax3_fused in T.vectorized(T.int64(16)):
                            with T.sblock("pad_temp"):
                                v_i0 = T.axis.spatial(T.int64(1), ax0)
                                v_i1 = T.axis.spatial(T.int64(11), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(16) + ry_0 + ax1)
                                v_i2 = T.axis.spatial(T.int64(11), ax2)
                                v_i3 = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(16) * T.int64(16) + ax3_fused)
                                T.reads(lv193[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(9) and T.int64(2) <= v_i2 and v_i2 < T.int64(9), lv193[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
                    for rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(7)):
                        for ff_3_fused in T.vectorized(T.int64(4)):
                            with T.sblock("group_conv2d_nhwc_update"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                                v_yy = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(16) + yy_1 + yy_2 + yy_3)
                                v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2 * T.int64(7) + xx_3)
                                v_ff = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(16) * T.int64(16) + ff_1 * T.int64(16) + ff_2 * T.int64(4) + ff_3_fused)
                                v_ry = T.axis.reduce(T.int64(5), ry_0 + ry_1)
                                v_rx = T.axis.reduce(T.int64(5), rx_0 * T.int64(5) + rx_1)
                                v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                                T.reads(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                                T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
            for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(1), T.int64(7)):
                for ax3_fused in T.vectorized(T.int64(16)):
                    with T.sblock("T_add"):
                        v_ax0 = T.axis.spatial(T.int64(1), ax0)
                        v_ax1 = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(16) + ax1)
                        v_ax2 = T.axis.spatial(T.int64(7), ax2)
                        v_ax3 = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(16) * T.int64(16) + ax3_fused)
                        T.reads(group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[v_ax0, T.int64(0), T.int64(0), v_ax3])
                        T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                        T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = group_conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[v_ax0, T.int64(0), T.int64(0), v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d26_add21_relu13(lv239: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(1024), T.int64(1), T.int64(1), T.int64(256)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1024)), "float32"), compute_intermediate: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(128), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2_init * T.int64(7) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), xx_1 + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused * T.int64(8) + ff_1 * T.int64(8) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(32), T.int64(1), T.int64(1), T.int64(1), T.int64(2), T.int64(1), T.int64(1), T.int64(8), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2 * T.int64(7) + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), xx_1 + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused * T.int64(8) + ff_1 * T.int64(8) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(256), rc_0 * T.int64(8) + rc_1)
                            T.reads(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff], lv239[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + lv239[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(1)):
                    for ax3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("compute"):
                            v_i0, v_i1 = T.axis.remap("SS", [ax0, ax1])
                            v_i2 = T.axis.spatial(T.int64(7), xx_1 + ax2)
                            v_i3 = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused * T.int64(8) + ax3_fused)
                            T.reads(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3], param_1[v_i0, T.int64(0), T.int64(0), v_i3])
                            T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                            compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3] + param_1[v_i0, T.int64(0), T.int64(0), v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d27_add21_relu13(lv243: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32"), param_0: T.Buffer((T.int64(1024), T.int64(5), T.int64(5), T.int64(1)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1024)), "float32"), compute_intermediate: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(11), T.int64(11), T.int64(1024)))
        group_conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused in T.parallel(T.int64(224), annotations={"pragma_auto_unroll_max_step": 256, "pragma_unroll_explicit": 1}):
            for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(11), T.int64(5)):
                for ax3_fused in T.vectorized(T.int64(32)):
                    with T.sblock("pad_temp"):
                        v_i0, v_i1 = T.axis.remap("SS", [ax0, ax1])
                        v_i2 = T.axis.spatial(T.int64(11), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(32) + ax2)
                        v_i3 = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(32) * T.int64(32) + ax3_fused)
                        T.reads(lv243[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3])
                        T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                        pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i1 and v_i1 < T.int64(9) and T.int64(2) <= v_i2 and v_i2 < T.int64(9), lv243[v_i0, v_i1 - T.int64(2), v_i2 - T.int64(2), v_i3], T.float32(0.0))
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(4)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init, ff_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(8), T.int64(1), T.int64(7), T.int64(1), T.int64(1)):
                    with T.sblock("group_conv2d_nhwc_init"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                        v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2_init * T.int64(7) + yy_3_init)
                        v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(32) + xx_1 + xx_2_init + xx_3_init)
                        v_ff = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(32) * T.int64(32) + ff_1 * T.int64(8) + ff_2_init + ff_3_init)
                        T.reads()
                        T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3, ff_3 in T.grid(T.int64(5), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(8), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1), T.int64(1)):
                    with T.sblock("group_conv2d_nhwc_update"):
                        v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                        v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2 * T.int64(7) + yy_3)
                        v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(32) + xx_1 + xx_2 + xx_3)
                        v_ff = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(32) * T.int64(32) + ff_1 * T.int64(8) + ff_2 + ff_3)
                        v_ry = T.axis.reduce(T.int64(5), ry_0 + ry_1)
                        v_rx = T.axis.reduce(T.int64(5), rx_0 + rx_1)
                        v_rc = T.axis.reduce(T.int64(1), rc_0 + rc_1)
                        T.reads(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                        T.writes(group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = group_conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy + v_ry, v_xx + v_rx, v_ff + v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
            for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(1)):
                for ax3_fused in T.vectorized(T.int64(32)):
                    with T.sblock("compute"):
                        v_i0, v_i1 = T.axis.remap("SS", [ax0, ax1])
                        v_i2 = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(32) + ax2)
                        v_i3 = T.axis.spatial(T.int64(1024), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(32) * T.int64(32) + ax3_fused)
                        T.reads(group_conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3], param_1[v_i0, T.int64(0), T.int64(0), v_i3])
                        T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                        compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(group_conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3] + param_1[v_i0, T.int64(0), T.int64(0), v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d28_add20_add22(lv247: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32"), param_0: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(1024)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(256)), "float32"), lv202: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), T_add_intermediate_1: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)))
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused in T.parallel(T.int64(56), annotations={"pragma_auto_unroll_max_step": 32, "pragma_unroll_explicit": 1}):
            for xx_1, ff_1 in T.grid(T.int64(1), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(7)):
                    for ff_3_fused_init in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(7) + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2_init * T.int64(7) + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused // T.int64(7) * T.int64(32) + ff_1 * T.int64(32) + ff_2_init * T.int64(8) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(64), T.int64(1), T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(16), T.int64(1), T.int64(1), T.int64(7)):
                    for ff_3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused % T.int64(7) + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), xx_1 * T.int64(7) + xx_2 * T.int64(7) + xx_3)
                            v_ff = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_fused // T.int64(7) * T.int64(32) + ff_1 * T.int64(32) + ff_2 * T.int64(8) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(1024), rc_0 * T.int64(16) + rc_1)
                            T.reads(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff], lv247[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + lv247[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(392)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_add1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(7), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(1792))
                    v_ax2 = T.axis.spatial(T.int64(7), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(1792) // T.int64(256))
                    v_ax3 = T.axis.spatial(T.int64(256), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(256))
                    T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[v_ax0, T.int64(0), T.int64(0), v_ax3], lv202[v_ax0, v_ax1, v_ax2, v_ax3])
                    T.writes(T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[v_ax0, T.int64(0), T.int64(0), v_ax3] + lv202[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d30_add23_relu14(lv270: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(512), T.int64(1), T.int64(1), T.int64(256)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(512)), "float32"), compute_intermediate: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)))
        for nn_0_yy_0_xx_0_ff_0_fused in T.parallel(T.int64(448), annotations={"pragma_auto_unroll_max_step": 8, "pragma_unroll_explicit": 1}):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2_init + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused // T.int64(64) + xx_1 + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_fused % T.int64(64) * T.int64(8) + ff_1 * T.int64(8) + ff_2_init * T.int64(8) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(64), T.int64(1), T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2 + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused // T.int64(64) + xx_1 + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_fused % T.int64(64) * T.int64(8) + ff_1 * T.int64(8) + ff_2 * T.int64(8) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(256), rc_0 * T.int64(4) + rc_1)
                            T.reads(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff], lv270[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + lv270[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(1)):
                    for ax3_fused in T.vectorized(T.int64(8)):
                        with T.sblock("compute"):
                            v_i0, v_i1 = T.axis.remap("SS", [ax0, ax1])
                            v_i2 = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused // T.int64(64) + ax2)
                            v_i3 = T.axis.spatial(T.int64(512), nn_0_yy_0_xx_0_ff_0_fused % T.int64(64) * T.int64(8) + ax3_fused)
                            T.reads(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3], param_1[v_i0, T.int64(0), T.int64(0), v_i3])
                            T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                            compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3] + param_1[v_i0, T.int64(0), T.int64(0), v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d32_add20_add22(lv274: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)), "float32"), param_0: T.Buffer((T.int64(256), T.int64(1), T.int64(1), T.int64(512)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(256)), "float32"), lv267: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), T_add_intermediate_1: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused in T.parallel(T.int64(56)):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(8)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2_init * T.int64(7) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(8) + xx_1 + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(8) * T.int64(32) + ff_1 * T.int64(4) + ff_2_init * T.int64(4) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(64), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(8), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2 * T.int64(7) + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(8) + xx_1 + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(8) * T.int64(32) + ff_1 * T.int64(4) + ff_2 * T.int64(4) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(512), rc_0 * T.int64(8) + rc_1)
                            T.reads(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff], lv274[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + lv274[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(7), T.int64(1)):
                    for ax3_fused in T.vectorized(T.int64(4)):
                        with T.sblock("T_add1"):
                            v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                            v_ax2 = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused // T.int64(8) + ax2)
                            v_ax3 = T.axis.spatial(T.int64(256), nn_0_yy_0_xx_0_ff_0_fused_fused % T.int64(8) * T.int64(32) + ff_1 * T.int64(4) + ax3_fused)
                            T.reads(conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_1[v_ax0, T.int64(0), T.int64(0), v_ax3], lv267[v_ax0, v_ax1, v_ax2, v_ax3])
                            T.writes(T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                            T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = conv2d_nhwc_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_1[v_ax0, T.int64(0), T.int64(0), v_ax3] + lv267[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True)
    def fused_conv2d33_add24_relu15(lv278: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(960), T.int64(1), T.int64(1), T.int64(256)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(960)), "float32"), compute_intermediate: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(960)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(960)))
        for nn_0_yy_0_xx_0_ff_0_fused_fused in T.parallel(T.int64(7)):
            for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(60)):
                for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused_init in T.vectorized(T.int64(16)):
                        with T.sblock("conv2d_nhwc_init"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2_init * T.int64(7) + yy_3_init)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused + xx_1 + xx_2_init + xx_3_init)
                            v_ff = T.axis.spatial(T.int64(960), ff_1 * T.int64(16) + ff_2_init * T.int64(16) + ff_3_fused_init)
                            T.reads()
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(64), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(7), T.int64(1)):
                    for ff_3_fused in T.vectorized(T.int64(16)):
                        with T.sblock("conv2d_nhwc_update"):
                            v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                            v_yy = T.axis.spatial(T.int64(7), yy_1 * T.int64(7) + yy_2 * T.int64(7) + yy_3)
                            v_xx = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused + xx_1 + xx_2 + xx_3)
                            v_ff = T.axis.spatial(T.int64(960), ff_1 * T.int64(16) + ff_2 * T.int64(16) + ff_3_fused)
                            v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                            v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                            v_rc = T.axis.reduce(T.int64(256), rc_0 * T.int64(4) + rc_1)
                            T.reads(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff], lv278[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                            T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                            T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                            conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + lv278[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
            for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(7), T.int64(1), T.int64(960)):
                with T.sblock("compute"):
                    v_i0, v_i1 = T.axis.remap("SS", [ax0, ax1])
                    v_i2 = T.axis.spatial(T.int64(7), nn_0_yy_0_xx_0_ff_0_fused_fused + ax2)
                    v_i3 = T.axis.spatial(T.int64(960), ax3)
                    T.reads(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3], param_1[v_i0, T.int64(0), T.int64(0), v_i3])
                    T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                    compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3] + param_1[v_i0, T.int64(0), T.int64(0), v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d34_add25_relu16(lv283: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(960)), "float32"), param_0: T.Buffer((T.int64(1280), T.int64(1), T.int64(1), T.int64(960)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1280)), "float32"), compute_intermediate: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1280)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1280)))
        for nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused in T.parallel(T.int64(320), annotations={"pragma_auto_unroll_max_step": 8, "pragma_unroll_explicit": 1}):
            for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init, ff_3_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                with T.sblock("conv2d_nhwc_init"):
                    v_nn = T.axis.spatial(T.int64(1), nn_2_init + nn_3_init)
                    v_yy = T.axis.spatial(T.int64(1), yy_2_init + yy_3_init)
                    v_xx = T.axis.spatial(T.int64(1), xx_2_init + xx_3_init)
                    v_ff = T.axis.spatial(T.int64(1280), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused * T.int64(4) + ff_2_init + ff_3_init)
                    T.reads()
                    T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                    T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
            for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3, ff_3 in T.grid(T.int64(1), T.int64(1), T.int64(192), T.int64(1), T.int64(1), T.int64(1), T.int64(4), T.int64(1), T.int64(1), T.int64(5), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                with T.sblock("conv2d_nhwc_update"):
                    v_nn = T.axis.spatial(T.int64(1), nn_2 + nn_3)
                    v_yy = T.axis.spatial(T.int64(1), yy_2 + yy_3)
                    v_xx = T.axis.spatial(T.int64(1), xx_2 + xx_3)
                    v_ff = T.axis.spatial(T.int64(1280), nn_0_yy_0_xx_0_ff_0_nn_1_yy_1_xx_1_ff_1_fused * T.int64(4) + ff_2 + ff_3)
                    v_ry = T.axis.reduce(T.int64(1), ry_0 + ry_1)
                    v_rx = T.axis.reduce(T.int64(1), rx_0 + rx_1)
                    v_rc = T.axis.reduce(T.int64(960), rc_0 * T.int64(5) + rc_1)
                    T.reads(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff], lv283[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                    T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                    T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                    conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + lv283[v_nn, v_yy + v_ry, v_xx + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
        for i0_i1_i2_i3_fused_0 in T.parallel(T.int64(40)):
            for i0_i1_i2_i3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("compute"):
                    v_i0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_i1 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_i2 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_i3 = T.axis.spatial(T.int64(1280), i0_i1_i2_i3_fused_0 * T.int64(32) + i0_i1_i2_i3_fused_1)
                    T.reads(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3], param_1[v_i0, v_i1, v_i2, v_i3])
                    T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                    compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3] + param_1[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_conv2d_add_relu(lv: T.Buffer((T.int64(1), T.int64(224), T.int64(224), T.int64(3)), "float32"), param_0: T.Buffer((T.int64(32), T.int64(3), T.int64(3), T.int64(3)), "float32"), param_1: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(32)), "float32"), compute_intermediate: T.Buffer((T.int64(1), T.int64(112), T.int64(112), T.int64(32)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(226), T.int64(226), T.int64(3)))
        conv2d_nhwc_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(112), T.int64(112), T.int64(32)))
        for nn_0_yy_0_fused_fused in T.parallel(T.int64(112), annotations={"pragma_auto_unroll_max_step": 8, "pragma_unroll_explicit": 1}):
            for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(3), T.int64(225)):
                for ax3_fused in T.vectorized(T.int64(3)):
                    with T.sblock("pad_temp"):
                        v_i0 = T.axis.spatial(T.int64(1), ax0)
                        v_i1 = T.axis.spatial(T.int64(226), nn_0_yy_0_fused_fused * T.int64(2) + ax1)
                        v_i2 = T.axis.spatial(T.int64(226), ax2)
                        v_i3 = T.axis.spatial(T.int64(3), ax3_fused)
                        T.reads(lv[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3])
                        T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                        pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i1 and v_i1 < T.int64(225) and T.int64(1) <= v_i2 and v_i2 < T.int64(225), lv[v_i0, v_i1 - T.int64(1), v_i2 - T.int64(1), v_i3], T.float32(0.0))
            for xx_0, ff_0 in T.grid(T.int64(2), T.int64(2)):
                for nn_1, yy_1, xx_1, ff_1 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(4)):
                    for nn_2_init, yy_2_init, xx_2_init, ff_2_init, nn_3_init, yy_3_init, xx_3_init in T.grid(T.int64(1), T.int64(1), T.int64(28), T.int64(1), T.int64(1), T.int64(1), T.int64(2)):
                        for ff_3_fused_init in T.vectorized(T.int64(4)):
                            with T.sblock("conv2d_nhwc_init"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2_init + nn_3_init)
                                v_yy = T.axis.spatial(T.int64(112), nn_0_yy_0_fused_fused + yy_1 + yy_2_init + yy_3_init)
                                v_xx = T.axis.spatial(T.int64(112), xx_0 * T.int64(56) + xx_1 * T.int64(56) + xx_2_init * T.int64(2) + xx_3_init)
                                v_ff = T.axis.spatial(T.int64(32), ff_0 * T.int64(16) + ff_1 * T.int64(4) + ff_2_init * T.int64(4) + ff_3_fused_init)
                                T.reads()
                                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = T.float32(0.0)
                    for ry_0, rx_0, rc_0, nn_2, yy_2, xx_2, ff_2, ry_1, rx_1, rc_1, nn_3, yy_3, xx_3 in T.grid(T.int64(1), T.int64(1), T.int64(3), T.int64(1), T.int64(1), T.int64(28), T.int64(1), T.int64(3), T.int64(3), T.int64(1), T.int64(1), T.int64(1), T.int64(2)):
                        for ff_3_fused in T.vectorized(T.int64(4)):
                            with T.sblock("conv2d_nhwc_update"):
                                v_nn = T.axis.spatial(T.int64(1), nn_1 + nn_2 + nn_3)
                                v_yy = T.axis.spatial(T.int64(112), nn_0_yy_0_fused_fused + yy_1 + yy_2 + yy_3)
                                v_xx = T.axis.spatial(T.int64(112), xx_0 * T.int64(56) + xx_1 * T.int64(56) + xx_2 * T.int64(2) + xx_3)
                                v_ff = T.axis.spatial(T.int64(32), ff_0 * T.int64(16) + ff_1 * T.int64(4) + ff_2 * T.int64(4) + ff_3_fused)
                                v_ry = T.axis.reduce(T.int64(3), ry_0 * T.int64(3) + ry_1)
                                v_rx = T.axis.reduce(T.int64(3), rx_0 * T.int64(3) + rx_1)
                                v_rc = T.axis.reduce(T.int64(3), rc_0 + rc_1)
                                T.reads(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff], pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_rc], param_0[v_ff, v_ry, v_rx, v_rc])
                                T.writes(conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff])
                                T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] = conv2d_nhwc_intermediate[v_nn, v_yy, v_xx, v_ff] + pad_temp[v_nn, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx, v_rc] * param_0[v_ff, v_ry, v_rx, v_rc]
                for ax0, ax1, ax2 in T.grid(T.int64(1), T.int64(1), T.int64(56)):
                    for ax3_fused in T.vectorized(T.int64(16)):
                        with T.sblock("compute"):
                            v_i0 = T.axis.spatial(T.int64(1), ax0)
                            v_i1 = T.axis.spatial(T.int64(112), nn_0_yy_0_fused_fused + ax1)
                            v_i2 = T.axis.spatial(T.int64(112), xx_0 * T.int64(56) + ax2)
                            v_i3 = T.axis.spatial(T.int64(32), ff_0 * T.int64(16) + ax3_fused)
                            T.reads(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3], param_1[v_i0, T.int64(0), T.int64(0), v_i3])
                            T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                            compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(conv2d_nhwc_intermediate[v_i0, v_i1, v_i2, v_i3] + param_1[v_i0, T.int64(0), T.int64(0), v_i3], T.float32(0.0))

    @T.prim_func(private=True)
    def fused_matmul_add26(lv288: T.Buffer((T.int64(1), T.int64(1280)), "float32"), param_0: T.Buffer((T.int64(1280), T.int64(1000)), "float32"), param_1: T.Buffer((T.int64(1000),), "float32"), T_add_intermediate: T.Buffer((T.int64(1), T.int64(1000)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        matmul_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(1000)))
        for i0_0_i1_0_i0_1_i1_1_fused in T.parallel(T.int64(2), annotations={"pragma_auto_unroll_max_step": 32, "pragma_unroll_explicit": 1}):
            for i0_2_init, i1_2_init, i0_3_init in T.grid(T.int64(1), T.int64(125), T.int64(1)):
                for i1_3_fused_init in T.vectorized(T.int64(4)):
                    with T.sblock("matmul_init"):
                        v_i0 = T.axis.spatial(T.int64(1), i0_2_init + i0_3_init)
                        v_i1 = T.axis.spatial(T.int64(1000), i0_0_i1_0_i0_1_i1_1_fused * T.int64(500) + i1_2_init * T.int64(4) + i1_3_fused_init)
                        T.reads()
                        T.writes(matmul_intermediate[v_i0, v_i1])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        matmul_intermediate[v_i0, v_i1] = T.float32(0.0)
            for k_0, i0_2, i1_2, k_1, i0_3 in T.grid(T.int64(128), T.int64(1), T.int64(125), T.int64(10), T.int64(1)):
                for i1_3_fused in T.vectorized(T.int64(4)):
                    with T.sblock("matmul_update"):
                        v_i0 = T.axis.spatial(T.int64(1), i0_2 + i0_3)
                        v_i1 = T.axis.spatial(T.int64(1000), i0_0_i1_0_i0_1_i1_1_fused * T.int64(500) + i1_2 * T.int64(4) + i1_3_fused)
                        v_k = T.axis.reduce(T.int64(1280), k_0 * T.int64(10) + k_1)
                        T.reads(matmul_intermediate[v_i0, v_i1], lv288[v_i0, v_k], param_0[v_k, v_i1])
                        T.writes(matmul_intermediate[v_i0, v_i1])
                        T.sblock_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                        matmul_intermediate[v_i0, v_i1] = matmul_intermediate[v_i0, v_i1] + lv288[v_i0, v_k] * param_0[v_k, v_i1]
        for ax0_ax1_fused_0 in T.parallel(T.int64(32)):
            for ax0_ax1_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_add"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(1000), ax0_ax1_fused_0 * T.int64(32) + ax0_ax1_fused_1)
                    T.where(ax0_ax1_fused_0 * T.int64(32) + ax0_ax1_fused_1 < T.int64(1000))
                    T.reads(matmul_intermediate[v_ax0, v_ax1], param_1[v_ax1])
                    T.writes(T_add_intermediate[v_ax0, v_ax1])
                    T_add_intermediate[v_ax0, v_ax1] = matmul_intermediate[v_ax0, v_ax1] + param_1[v_ax1]

    @T.prim_func(private=True)
    def fused_quantize14_dequantize14_transpose30(lv157: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), T_transpose_intermediate: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        quantized_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "int8")
        dequantized_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("quantized"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv157[v_i0, v_i1, v_i2, v_i3])
                T.writes(quantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                quantized_intermediate[v_i0, v_i1, v_i2, v_i3] = T.Cast("int8", T.max(T.min(T.round(lv157[v_i0, v_i1, v_i2, v_i3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("dequantized"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(quantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(dequantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                dequantized_intermediate[v_i0, v_i1, v_i2, v_i3] = T.Cast("float32", T.Cast("int32", quantized_intermediate[v_i0, v_i1, v_i2, v_i3])) * T.float32(0.0099999997764825821)
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(7), T.int64(7), T.int64(256)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(dequantized_intermediate[v_ax0, v_ax3, v_ax1, v_ax2])
                T.writes(T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = dequantized_intermediate[v_ax0, v_ax3, v_ax1, v_ax2]

    @T.prim_func(private=True)
    def fused_quantize5_dequantize5_transpose12(lv24: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32"), T_transpose_intermediate: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_fused in T.parallel(T.int64(784)):
            for ax3 in range(T.int64(80)):
                with T.sblock("T_transpose"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(28), ax0_ax1_ax2_fused // T.int64(28))
                    v_ax2 = T.axis.spatial(T.int64(28), ax0_ax1_ax2_fused % T.int64(28))
                    v_ax3 = T.axis.spatial(T.int64(80), ax3)
                    T.reads(lv24[v_ax0, v_ax3, v_ax1, v_ax2])
                    T.writes(T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv24[v_ax0, v_ax3, v_ax1, v_ax2] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_quantize9_dequantize9_transpose20(lv53: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), T_transpose_intermediate: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_fused in T.parallel(T.int64(196)):
            for ax3 in range(T.int64(160)):
                with T.sblock("T_transpose"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(14), ax0_ax1_ax2_fused // T.int64(14))
                    v_ax2 = T.axis.spatial(T.int64(14), ax0_ax1_ax2_fused % T.int64(14))
                    v_ax3 = T.axis.spatial(T.int64(160), ax3)
                    T.reads(lv53[v_ax0, v_ax3, v_ax1, v_ax2])
                    T.writes(T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv53[v_ax0, v_ax3, v_ax1, v_ax2] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose11_quantize5_dequantize5_add5(lv34: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(80), T.int64(1), T.int64(1)), "float32"), T_add_intermediate: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused in T.parallel(T.int64(80)):
            for ax2 in range(T.int64(28)):
                for ax3_fused in T.vectorized(T.int64(28)):
                    with T.sblock("T_add"):
                        v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                        v_ax1, v_ax2, v_ax3 = T.axis.remap("SSS", [ax0_ax1_fused, ax2, ax3_fused])
                        T.reads(lv34[v_ax0, v_ax2, v_ax3, v_ax1], param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                        T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                        T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv34[v_ax0, v_ax2, v_ax3, v_ax1] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func(private=True)
    def fused_transpose11_quantize5_dequantize5_add5_add7_quantize5_dequantize5_transpose12(lv58: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(80), T.int64(1), T.int64(1)), "float32"), lv24: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_fused in T.parallel(T.int64(784)):
            for ax3 in range(T.int64(80)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(28), ax0_ax1_ax2_fused // T.int64(28))
                    v_ax2 = T.axis.spatial(T.int64(28), ax0_ax1_ax2_fused % T.int64(28))
                    v_ax3 = T.axis.spatial(T.int64(80), ax3)
                    T.reads(lv58[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], lv24[v_ax0, v_ax3, v_ax1, v_ax2])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round((T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv58[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)] + lv24[v_ax0, v_ax3, v_ax1, v_ax2]) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose11_quantize5_dequantize5_add5_quantize5_dequantize5_transpose12(lv40: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(80), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(80)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(1960)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(28), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(2240))
                    v_ax2 = T.axis.spatial(T.int64(28), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(2240) // T.int64(80))
                    v_ax3 = T.axis.spatial(T.int64(80), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(80))
                    T.reads(lv40[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round((T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv40[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)]) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose13_quantize6_dequantize6_add6_relu4_quantize6_dequantize6_transpose14(lv46: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(160), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(160)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(3920)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(28), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(4480))
                    v_ax2 = T.axis.spatial(T.int64(28), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(4480) // T.int64(160))
                    v_ax3 = T.axis.spatial(T.int64(160), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(160))
                    T.reads(lv46[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv46[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose15_quantize7_dequantize7_add8_relu5_quantize7_dequantize7_transpose16(lv70: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(480)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(480), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(480)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        T_transpose_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)))
        quantized_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)), "int8")
        dequantized_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)))
        compute_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)))
        quantized_intermediate_1 = T.sblock_alloc_buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)), "int8")
        dequantized_intermediate_1 = T.sblock_alloc_buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)))
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv70[v_ax0, v_ax2, v_ax3, v_ax1])
                T.writes(T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = lv70[v_ax0, v_ax2, v_ax3, v_ax1]
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28)):
            with T.sblock("quantized"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_transpose_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(quantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                quantized_intermediate[v_i0, v_i1, v_i2, v_i3] = T.Cast("int8", T.max(T.min(T.round(T_transpose_intermediate[v_i0, v_i1, v_i2, v_i3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28)):
            with T.sblock("dequantized"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(quantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(dequantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                dequantized_intermediate[v_i0, v_i1, v_i2, v_i3] = T.Cast("float32", T.Cast("int32", quantized_intermediate[v_i0, v_i1, v_i2, v_i3])) * T.float32(0.0099999997764825821)
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(dequantized_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = dequantized_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)]
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28)):
            with T.sblock("quantized1"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(quantized_intermediate_1[v_i0, v_i1, v_i2, v_i3])
                quantized_intermediate_1[v_i0, v_i1, v_i2, v_i3] = T.Cast("int8", T.max(T.min(T.round(compute_intermediate[v_i0, v_i1, v_i2, v_i3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28)):
            with T.sblock("dequantized1"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(quantized_intermediate_1[v_i0, v_i1, v_i2, v_i3])
                T.writes(dequantized_intermediate_1[v_i0, v_i1, v_i2, v_i3])
                dequantized_intermediate_1[v_i0, v_i1, v_i2, v_i3] = T.Cast("float32", T.Cast("int32", quantized_intermediate_1[v_i0, v_i1, v_i2, v_i3])) * T.float32(0.0099999997764825821)
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(28), T.int64(28), T.int64(480)):
            with T.sblock("T_transpose1"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(dequantized_intermediate_1[v_ax0, v_ax3, v_ax1, v_ax2])
                T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = dequantized_intermediate_1[v_ax0, v_ax3, v_ax1, v_ax2]

    @T.prim_func(private=True)
    def fused_transpose17_quantize8_dequantize8_add9_relu6_quantize8_dequantize8_transpose18(lv76: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(480)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(480), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(480)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(2940)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(6720))
                    v_ax2 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(6720) // T.int64(480))
                    v_ax3 = T.axis.spatial(T.int64(480), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(480))
                    T.reads(lv76[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv76[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose19_quantize9_dequantize9_add10(lv82: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(160), T.int64(1), T.int64(1)), "float32"), T_add_intermediate: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused in T.parallel(T.int64(160)):
            for ax2 in range(T.int64(14)):
                for ax3_fused in T.vectorized(T.int64(14)):
                    with T.sblock("T_add"):
                        v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                        v_ax1, v_ax2, v_ax3 = T.axis.remap("SSS", [ax0_ax1_fused, ax2, ax3_fused])
                        T.reads(lv82[v_ax0, v_ax2, v_ax3, v_ax1], param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                        T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                        T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv82[v_ax0, v_ax2, v_ax3, v_ax1] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func(private=True)
    def fused_transpose19_quantize9_dequantize9_add10_add12(lv106: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(160), T.int64(1), T.int64(1)), "float32"), lv53: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), T_add_intermediate_1: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused in T.parallel(T.int64(160)):
            for ax2 in range(T.int64(14)):
                for ax3_fused in T.vectorized(T.int64(14)):
                    with T.sblock("T_add1"):
                        v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                        v_ax1, v_ax2, v_ax3 = T.axis.remap("SSS", [ax0_ax1_fused, ax2, ax3_fused])
                        T.reads(lv106[v_ax0, v_ax2, v_ax3, v_ax1], param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)], lv53[v_ax0, v_ax1, v_ax2, v_ax3])
                        T.writes(T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                        T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv106[v_ax0, v_ax2, v_ax3, v_ax1] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)] + lv53[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True)
    def fused_transpose19_quantize9_dequantize9_add10_add12_quantize9_dequantize9_transpose20(lv226: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(160), T.int64(1), T.int64(1)), "float32"), lv132: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_fused in T.parallel(T.int64(196)):
            for ax3 in range(T.int64(160)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(14), ax0_ax1_ax2_fused // T.int64(14))
                    v_ax2 = T.axis.spatial(T.int64(14), ax0_ax1_ax2_fused % T.int64(14))
                    v_ax3 = T.axis.spatial(T.int64(160), ax3)
                    T.reads(lv226[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], lv132[v_ax0, v_ax3, v_ax1, v_ax2])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round((T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv226[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)] + lv132[v_ax0, v_ax3, v_ax1, v_ax2]) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose19_quantize9_dequantize9_add10_quantize9_dequantize9_transpose20(lv88: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(160), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(160)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(980)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(2240))
                    v_ax2 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(2240) // T.int64(160))
                    v_ax3 = T.axis.spatial(T.int64(160), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(160))
                    T.reads(lv88[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round((T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv88[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)]) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose1_quantize_dequantize_transpose2(lv3: T.Buffer((T.int64(1), T.int64(112), T.int64(112), T.int64(32)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(112), T.int64(112), T.int64(32)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(12544)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(112), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(3584))
                    v_ax2 = T.axis.spatial(T.int64(112), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(3584) // T.int64(32))
                    v_ax3 = T.axis.spatial(T.int64(32), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(32))
                    T.reads(lv3[v_ax0, v_ax1, v_ax2, v_ax3])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv3[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22(lv94: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(640), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(640)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(3920)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(8960))
                    v_ax2 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(8960) // T.int64(640))
                    v_ax3 = T.axis.spatial(T.int64(640), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(640))
                    T.reads(lv94[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv94[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose23_quantize11_dequantize11_add13_relu8_quantize11_dequantize11_transpose24(lv202: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(320)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(320), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(320)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(1960)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(4480))
                    v_ax2 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(4480) // T.int64(320))
                    v_ax3 = T.axis.spatial(T.int64(320), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(320))
                    T.reads(lv202[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv202[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose25_quantize12_dequantize12_add14_relu9_quantize12_dequantize12_transpose26(lv238: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(960)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(960), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(14), T.int64(14), T.int64(960)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(5880)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(13440))
                    v_ax2 = T.axis.spatial(T.int64(14), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(13440) // T.int64(960))
                    v_ax3 = T.axis.spatial(T.int64(960), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(960))
                    T.reads(lv238[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv238[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose27_quantize13_dequantize13_add15_relu10_quantize13_dequantize13_transpose28(lv244: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(960)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(960), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(960)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(1470)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(7), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(6720))
                    v_ax2 = T.axis.spatial(T.int64(7), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(6720) // T.int64(960))
                    v_ax3 = T.axis.spatial(T.int64(960), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(960))
                    T.reads(lv244[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv244[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose29_quantize14_dequantize14_add16(lv250: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(256), T.int64(1), T.int64(1)), "float32"), T_add_intermediate: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        T_transpose_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)))
        quantized_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "int8")
        dequantized_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)))
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv250[v_ax0, v_ax2, v_ax3, v_ax1])
                T.writes(T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = lv250[v_ax0, v_ax2, v_ax3, v_ax1]
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("quantized"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_transpose_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(quantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                quantized_intermediate[v_i0, v_i1, v_i2, v_i3] = T.Cast("int8", T.max(T.min(T.round(T_transpose_intermediate[v_i0, v_i1, v_i2, v_i3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("dequantized"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(quantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(dequantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                dequantized_intermediate[v_i0, v_i1, v_i2, v_i3] = T.Cast("float32", T.Cast("int32", quantized_intermediate[v_i0, v_i1, v_i2, v_i3])) * T.float32(0.0099999997764825821)
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(dequantized_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = dequantized_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func(private=True)
    def fused_transpose29_quantize14_dequantize14_add16_add18(lv274: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(256), T.int64(1), T.int64(1)), "float32"), lv157: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), T_add_intermediate_1: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused in T.parallel(T.int64(256)):
            for ax2 in range(T.int64(7)):
                for ax3_fused in T.vectorized(T.int64(7)):
                    with T.sblock("T_add1"):
                        v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                        v_ax1, v_ax2, v_ax3 = T.axis.remap("SSS", [ax0_ax1_fused, ax2, ax3_fused])
                        T.reads(lv274[v_ax0, v_ax2, v_ax3, v_ax1], param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)], lv157[v_ax0, v_ax1, v_ax2, v_ax3])
                        T.writes(T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                        T_add_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv274[v_ax0, v_ax2, v_ax3, v_ax1] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)] + lv157[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func(private=True)
    def fused_transpose29_quantize14_dequantize14_add16_quantize14_dequantize14_transpose30(lv256: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(256), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(392)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(7), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(1792))
                    v_ax2 = T.axis.spatial(T.int64(7), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(1792) // T.int64(256))
                    v_ax3 = T.axis.spatial(T.int64(256), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(256))
                    T.reads(lv256[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round((T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv256[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)]) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose31_quantize15_dequantize15_add17_relu11_quantize15_dequantize15_transpose32(lv262: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(1024), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(1024)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        T_transpose_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)))
        quantized_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "int8")
        dequantized_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)))
        T_add_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)))
        compute_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)))
        quantized_intermediate_1 = T.sblock_alloc_buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "int8")
        dequantized_intermediate_1 = T.sblock_alloc_buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)))
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv262[v_ax0, v_ax2, v_ax3, v_ax1])
                T.writes(T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = lv262[v_ax0, v_ax2, v_ax3, v_ax1]
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("quantized"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_transpose_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(quantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                quantized_intermediate[v_i0, v_i1, v_i2, v_i3] = T.Cast("int8", T.max(T.min(T.round(T_transpose_intermediate[v_i0, v_i1, v_i2, v_i3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("dequantized"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(quantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(dequantized_intermediate[v_i0, v_i1, v_i2, v_i3])
                dequantized_intermediate[v_i0, v_i1, v_i2, v_i3] = T.Cast("float32", T.Cast("int32", quantized_intermediate[v_i0, v_i1, v_i2, v_i3])) * T.float32(0.0099999997764825821)
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(dequantized_intermediate[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = dequantized_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] + param_0[v_ax0, v_ax1, T.int64(0), T.int64(0)]
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(T_add_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                compute_intermediate[v_i0, v_i1, v_i2, v_i3] = T.max(T_add_intermediate[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("quantized1"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(compute_intermediate[v_i0, v_i1, v_i2, v_i3])
                T.writes(quantized_intermediate_1[v_i0, v_i1, v_i2, v_i3])
                quantized_intermediate_1[v_i0, v_i1, v_i2, v_i3] = T.Cast("int8", T.max(T.min(T.round(compute_intermediate[v_i0, v_i1, v_i2, v_i3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("dequantized1"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(quantized_intermediate_1[v_i0, v_i1, v_i2, v_i3])
                T.writes(dequantized_intermediate_1[v_i0, v_i1, v_i2, v_i3])
                dequantized_intermediate_1[v_i0, v_i1, v_i2, v_i3] = T.Cast("float32", T.Cast("int32", quantized_intermediate_1[v_i0, v_i1, v_i2, v_i3])) * T.float32(0.0099999997764825821)
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(7), T.int64(7), T.int64(1024)):
            with T.sblock("T_transpose1"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(dequantized_intermediate_1[v_ax0, v_ax3, v_ax1, v_ax2])
                T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = dequantized_intermediate_1[v_ax0, v_ax3, v_ax1, v_ax2]

    @T.prim_func(private=True)
    def fused_transpose33_quantize16_dequantize16_add19_relu12_quantize16_dequantize16_transpose34(lv364: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(512), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(512)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(784)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(7), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(3584))
                    v_ax2 = T.axis.spatial(T.int64(7), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(3584) // T.int64(512))
                    v_ax3 = T.axis.spatial(T.int64(512), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(512))
                    T.reads(lv364[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv364[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose35_reshape(lv287: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(1280)), "float32"), T_reshape_intermediate: T.Buffer((T.int64(1), T.int64(1280)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        T_transpose_intermediate = T.sblock_alloc_buffer((T.int64(1), T.int64(1280), T.int64(1), T.int64(1)))
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1280), T.int64(1), T.int64(1)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv287[v_ax0, v_ax2, v_ax3, v_ax1])
                T.writes(T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3])
                T_transpose_intermediate[v_ax0, v_ax1, v_ax2, v_ax3] = lv287[v_ax0, v_ax2, v_ax3, v_ax1]
        for ax0, ax1 in T.grid(T.int64(1), T.int64(1280)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(T_transpose_intermediate[T.int64(0), v_ax1 % T.int64(1280), T.int64(0), T.int64(0)])
                T.writes(T_reshape_intermediate[v_ax0, v_ax1])
                T_reshape_intermediate[v_ax0, v_ax1] = T_transpose_intermediate[T.int64(0), v_ax1 % T.int64(1280), T.int64(0), T.int64(0)]

    @T.prim_func(private=True)
    def fused_transpose3_quantize1_dequantize1_add1_relu1_quantize1_dequantize1_transpose4(lv4: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(128)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(128), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(128)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(12544)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(56), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(7168))
                    v_ax2 = T.axis.spatial(T.int64(56), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(7168) // T.int64(128))
                    v_ax3 = T.axis.spatial(T.int64(128), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(128))
                    T.reads(lv4[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv4[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose5_quantize2_dequantize2_add2_quantize2_dequantize2_transpose6(lv10: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(48)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(48), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(48)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(4704)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(56), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(2688))
                    v_ax2 = T.axis.spatial(T.int64(56), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(2688) // T.int64(48))
                    v_ax3 = T.axis.spatial(T.int64(48), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(48))
                    T.reads(lv10[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round((T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv10[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)]) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose7_quantize3_dequantize3_add3_relu2_quantize3_dequantize3_transpose8(lv22: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(192)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(192), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(56), T.int64(56), T.int64(192)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(18816)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(56), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(10752))
                    v_ax2 = T.axis.spatial(T.int64(56), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(10752) // T.int64(192))
                    v_ax3 = T.axis.spatial(T.int64(192), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(192))
                    T.reads(lv22[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv22[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def fused_transpose9_quantize4_dequantize4_add4_relu3_quantize4_dequantize4_transpose10(lv28: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(192)), "float32"), param_0: T.Buffer((T.int64(1), T.int64(192), T.int64(1), T.int64(1)), "float32"), T_transpose_intermediate_1: T.Buffer((T.int64(1), T.int64(28), T.int64(28), T.int64(192)), "float32")):
        T.func_attr({"tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_ax2_ax3_fused_0 in T.parallel(T.int64(4704)):
            for ax0_ax1_ax2_ax3_fused_1 in T.vectorized(T.int64(32)):
                with T.sblock("T_transpose1"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1 = T.axis.spatial(T.int64(28), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) // T.int64(5376))
                    v_ax2 = T.axis.spatial(T.int64(28), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(5376) // T.int64(192))
                    v_ax3 = T.axis.spatial(T.int64(192), (ax0_ax1_ax2_ax3_fused_0 * T.int64(32) + ax0_ax1_ax2_ax3_fused_1) % T.int64(192))
                    T.reads(lv28[v_ax0, v_ax1, v_ax2, v_ax3], param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)])
                    T.writes(T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose_intermediate_1[v_ax0, v_ax1, v_ax2, v_ax3] = T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(T.max(T.Cast("float32", T.Cast("int32", T.Cast("int8", T.max(T.min(T.round(lv28[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821) + param_0[v_ax0, v_ax3, T.int64(0), T.int64(0)], T.float32(0.0)) / T.float32(0.0099999997764825821)), T.float32(127.0)), T.float32(-128.0))))) * T.float32(0.0099999997764825821)

    @T.prim_func(private=True)
    def mean(lv282: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(960)), "float32"), T_divide: T.Buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(960)), "float32")):
        T.func_attr({"op_pattern": 4, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        lv282_red = T.sblock_alloc_buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(960)))
        lv282_red_rf = T.sblock_alloc_buffer((T.int64(1), T.int64(1), T.int64(1), T.int64(960), T.int64(7)))
        for ax0_ax1_ax2_ax3_fused in T.parallel(T.int64(960), annotations={"pragma_auto_unroll_max_step": 32, "pragma_unroll_explicit": 1}):
            for ax0_init, ax0_init_1, ax1_init, ax2_init, ax3_init, ax4_init in T.grid(T.int64(7), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                with T.sblock("lv282_red_rf_init"):
                    vk1_k2_fused_1 = T.axis.spatial(T.int64(7), ax0_init + ax0_init_1)
                    v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax1_init, ax2_init, ax3_init])
                    v_ax3 = T.axis.spatial(T.int64(960), ax0_ax1_ax2_ax3_fused + ax4_init)
                    T.reads()
                    T.writes(lv282_red_rf[v_ax0, v_ax1, v_ax2, v_ax3, vk1_k2_fused_1])
                    lv282_red_rf[v_ax0, v_ax1, v_ax2, v_ax3, vk1_k2_fused_1] = T.float32(0.0)
            for ax1_init, ax2_init, ax3_init, ax4_init in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                with T.sblock("lv282_red_init"):
                    v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax1_init, ax2_init, ax3_init])
                    v_ax3 = T.axis.spatial(T.int64(960), ax0_ax1_ax2_ax3_fused + ax4_init)
                    T.reads()
                    T.writes(lv282_red[v_ax0, v_ax1, v_ax2, v_ax3])
                    lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] = T.float32(0.0)
            for ax0 in range(T.int64(7)):
                for ax0_1, ax1, ax2, ax3, ax4, ax5 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(1), T.int64(7)):
                    with T.sblock("lv282_red_rf_update"):
                        vk1_k2_fused_1 = T.axis.spatial(T.int64(7), ax0 + ax0_1)
                        v_ax0, v_ax1, v_ax2 = T.axis.remap("SSS", [ax1, ax2, ax3])
                        v_ax3 = T.axis.spatial(T.int64(960), ax0_ax1_ax2_ax3_fused + ax4)
                        vk1_k2_fused_0 = T.axis.reduce(T.int64(7), ax5)
                        T.reads(lv282_red_rf[v_ax0, v_ax1, v_ax2, v_ax3, vk1_k2_fused_1], lv282[v_ax0, (vk1_k2_fused_0 * T.int64(7) + vk1_k2_fused_1) // T.int64(7), (vk1_k2_fused_0 * T.int64(7) + vk1_k2_fused_1) % T.int64(7), v_ax3])
                        T.writes(lv282_red_rf[v_ax0, v_ax1, v_ax2, v_ax3, vk1_k2_fused_1])
                        lv282_red_rf[v_ax0, v_ax1, v_ax2, v_ax3, vk1_k2_fused_1] = lv282_red_rf[v_ax0, v_ax1, v_ax2, v_ax3, vk1_k2_fused_1] + lv282[v_ax0, (vk1_k2_fused_0 * T.int64(7) + vk1_k2_fused_1) // T.int64(7), (vk1_k2_fused_0 * T.int64(7) + vk1_k2_fused_1) % T.int64(7), v_ax3]
                for ax1, ax2, ax3, ax4 in T.grid(T.int64(1), T.int64(1), T.int64(1), T.int64(1)):
                    with T.sblock("lv282_red_update"):
                        vk1_k2_fused_1, v_ax0, v_ax1, v_ax2 = T.axis.remap("RSSS", [ax0, ax1, ax2, ax3])
                        v_ax3 = T.axis.spatial(T.int64(960), ax0_ax1_ax2_ax3_fused + ax4)
                        T.reads(lv282_red[v_ax0, v_ax1, v_ax2, v_ax3], lv282_red_rf[v_ax0, v_ax1, v_ax2, v_ax3, vk1_k2_fused_1])
                        T.writes(lv282_red[v_ax0, v_ax1, v_ax2, v_ax3])
                        lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] = lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] + lv282_red_rf[v_ax0, v_ax1, v_ax2, v_ax3, vk1_k2_fused_1]
            with T.sblock("T_divide"):
                v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                v_ax1 = T.axis.spatial(T.int64(1), T.int64(0))
                v_ax2 = T.axis.spatial(T.int64(1), T.int64(0))
                v_ax3 = T.axis.spatial(T.int64(960), ax0_ax1_ax2_ax3_fused)
                T.reads(lv282_red[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_divide[v_ax0, v_ax1, v_ax2, v_ax3])
                T_divide[v_ax0, v_ax1, v_ax2, v_ax3] = lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(49.0)

    @T.prim_func(private=True)
    def transpose(x: T.Buffer((T.int64(1), T.int64(3), T.int64(224), T.int64(224)), "float32"), T_transpose: T.Buffer((T.int64(1), T.int64(224), T.int64(224), T.int64(3)), "float32")):
        T.func_attr({"op_pattern": 2, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused in T.parallel(T.int64(224)):
            for ax2 in range(T.int64(224)):
                for ax3_fused in T.vectorized(T.int64(3)):
                    with T.sblock("T_transpose"):
                        v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                        v_ax1, v_ax2, v_ax3 = T.axis.remap("SSS", [ax0_ax1_fused, ax2, ax3_fused])
                        T.reads(x[v_ax0, v_ax3, v_ax1, v_ax2])
                        T.writes(T_transpose[v_ax0, v_ax1, v_ax2, v_ax3])
                        T_transpose[v_ax0, v_ax1, v_ax2, v_ax3] = x[v_ax0, v_ax3, v_ax1, v_ax2]

    @T.prim_func(private=True)
    def transpose30(lv253: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), T_transpose: T.Buffer((T.int64(1), T.int64(7), T.int64(7), T.int64(256)), "float32")):
        T.func_attr({"op_pattern": 2, "tir.is_scheduled": True, "tir.noalias": True})
        # with T.sblock("root"):
        for ax0_ax1_fused in T.parallel(T.int64(7)):
            for ax2, ax3 in T.grid(T.int64(7), T.int64(256)):
                with T.sblock("T_transpose"):
                    v_ax0 = T.axis.spatial(T.int64(1), T.int64(0))
                    v_ax1, v_ax2, v_ax3 = T.axis.remap("SSS", [ax0_ax1_fused, ax2, ax3])
                    T.reads(lv253[v_ax0, v_ax3, v_ax1, v_ax2])
                    T.writes(T_transpose[v_ax0, v_ax1, v_ax2, v_ax3])
                    T_transpose[v_ax0, v_ax1, v_ax2, v_ax3] = lv253[v_ax0, v_ax3, v_ax1, v_ax2]

    @R.function
    def main(x: R.Tensor((1, 3, 224, 224), dtype="float32")) -> R.Tensor((1, 1000), dtype="float32"):
        R.func_attr({"num_input": 1})
        cls = Module
        with R.dataflow():
            lv = R.call_tir(cls.transpose, (x,), out_sinfo=R.Tensor((1, 224, 224, 3), dtype="float32"))
            lv_1 = R.call_tir(cls.fused_conv2d_add_relu, (lv, metadata["relax.expr.Constant"][0], metadata["relax.expr.Constant"][1]), out_sinfo=R.Tensor((1, 112, 112, 32), dtype="float32"))
            lv1 = R.call_tir(cls.fused_transpose1_quantize_dequantize_transpose2, (lv_1,), out_sinfo=R.Tensor((1, 112, 112, 32), dtype="float32"))
            lv4 = R.call_tir(cls.conv2d1, (lv1, metadata["relax.expr.Constant"][2]), out_sinfo=R.Tensor((1, 56, 56, 128), dtype="float32"))
            lv2 = R.call_tir(cls.fused_transpose3_quantize1_dequantize1_add1_relu1_quantize1_dequantize1_transpose4, (lv4, metadata["relax.expr.Constant"][3]), out_sinfo=R.Tensor((1, 56, 56, 128), dtype="float32"))
            lv10 = R.call_tir(cls.conv2d2, (lv2, metadata["relax.expr.Constant"][4]), out_sinfo=R.Tensor((1, 56, 56, 48), dtype="float32"))
            lv3 = R.call_tir(cls.fused_transpose5_quantize2_dequantize2_add2_quantize2_dequantize2_transpose6, (lv10, metadata["relax.expr.Constant"][5]), out_sinfo=R.Tensor((1, 56, 56, 48), dtype="float32"))
            lv16 = R.call_tir(cls.conv2d3, (lv3, metadata["relax.expr.Constant"][6]), out_sinfo=R.Tensor((1, 56, 56, 48), dtype="float32"))
            lv4_1 = R.call_tir(cls.fused_transpose5_quantize2_dequantize2_add2_quantize2_dequantize2_transpose6, (lv16, metadata["relax.expr.Constant"][7]), out_sinfo=R.Tensor((1, 56, 56, 48), dtype="float32"))
            lv22 = R.call_tir(cls.conv2d4, (lv4_1, metadata["relax.expr.Constant"][8]), out_sinfo=R.Tensor((1, 56, 56, 192), dtype="float32"))
            lv5 = R.call_tir(cls.fused_transpose7_quantize3_dequantize3_add3_relu2_quantize3_dequantize3_transpose8, (lv22, metadata["relax.expr.Constant"][9]), out_sinfo=R.Tensor((1, 56, 56, 192), dtype="float32"))
            lv28 = R.call_tir(cls.conv2d5, (lv5, metadata["relax.expr.Constant"][10]), out_sinfo=R.Tensor((1, 28, 28, 192), dtype="float32"))
            lv6 = R.call_tir(cls.fused_transpose9_quantize4_dequantize4_add4_relu3_quantize4_dequantize4_transpose10, (lv28, metadata["relax.expr.Constant"][11]), out_sinfo=R.Tensor((1, 28, 28, 192), dtype="float32"))
            lv34 = R.call_tir(cls.conv2d6, (lv6, metadata["relax.expr.Constant"][12]), out_sinfo=R.Tensor((1, 28, 28, 80), dtype="float32"))
            lv7 = R.call_tir(cls.fused_transpose11_quantize5_dequantize5_add5, (lv34, metadata["relax.expr.Constant"][13]), out_sinfo=R.Tensor((1, 80, 28, 28), dtype="float32"))
            lv8 = R.call_tir(cls.fused_quantize5_dequantize5_transpose12, (lv7,), out_sinfo=R.Tensor((1, 28, 28, 80), dtype="float32"))
            lv40 = R.call_tir(cls.conv2d7, (lv8, metadata["relax.expr.Constant"][14]), out_sinfo=R.Tensor((1, 28, 28, 80), dtype="float32"))
            lv9 = R.call_tir(cls.fused_transpose11_quantize5_dequantize5_add5_quantize5_dequantize5_transpose12, (lv40, metadata["relax.expr.Constant"][15]), out_sinfo=R.Tensor((1, 28, 28, 80), dtype="float32"))
            lv46 = R.call_tir(cls.conv2d8, (lv9, metadata["relax.expr.Constant"][16]), out_sinfo=R.Tensor((1, 28, 28, 160), dtype="float32"))
            lv10_1 = R.call_tir(cls.fused_transpose13_quantize6_dequantize6_add6_relu4_quantize6_dequantize6_transpose14, (lv46, metadata["relax.expr.Constant"][17]), out_sinfo=R.Tensor((1, 28, 28, 160), dtype="float32"))
            lv52 = R.call_tir(cls.conv2d9, (lv10_1, metadata["relax.expr.Constant"][18]), out_sinfo=R.Tensor((1, 28, 28, 160), dtype="float32"))
            lv11 = R.call_tir(cls.fused_transpose13_quantize6_dequantize6_add6_relu4_quantize6_dequantize6_transpose14, (lv52, metadata["relax.expr.Constant"][19]), out_sinfo=R.Tensor((1, 28, 28, 160), dtype="float32"))
            lv58 = R.call_tir(cls.conv2d10, (lv11, metadata["relax.expr.Constant"][20]), out_sinfo=R.Tensor((1, 28, 28, 80), dtype="float32"))
            lv12 = R.call_tir(cls.fused_transpose11_quantize5_dequantize5_add5_add7_quantize5_dequantize5_transpose12, (lv58, metadata["relax.expr.Constant"][21], lv7), out_sinfo=R.Tensor((1, 28, 28, 80), dtype="float32"))
            lv64 = R.call_tir(cls.conv2d7, (lv12, metadata["relax.expr.Constant"][22]), out_sinfo=R.Tensor((1, 28, 28, 80), dtype="float32"))
            lv13 = R.call_tir(cls.fused_transpose11_quantize5_dequantize5_add5_quantize5_dequantize5_transpose12, (lv64, metadata["relax.expr.Constant"][23]), out_sinfo=R.Tensor((1, 28, 28, 80), dtype="float32"))
            lv70 = R.call_tir(cls.conv2d11, (lv13, metadata["relax.expr.Constant"][24]), out_sinfo=R.Tensor((1, 28, 28, 480), dtype="float32"))
            lv14 = R.call_tir(cls.fused_transpose15_quantize7_dequantize7_add8_relu5_quantize7_dequantize7_transpose16, (lv70, metadata["relax.expr.Constant"][25]), out_sinfo=R.Tensor((1, 28, 28, 480), dtype="float32"))
            lv76 = R.call_tir(cls.conv2d12, (lv14, metadata["relax.expr.Constant"][26]), out_sinfo=R.Tensor((1, 14, 14, 480), dtype="float32"))
            lv15 = R.call_tir(cls.fused_transpose17_quantize8_dequantize8_add9_relu6_quantize8_dequantize8_transpose18, (lv76, metadata["relax.expr.Constant"][27]), out_sinfo=R.Tensor((1, 14, 14, 480), dtype="float32"))
            lv82 = R.call_tir(cls.conv2d13, (lv15, metadata["relax.expr.Constant"][28]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv16_1 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10, (lv82, metadata["relax.expr.Constant"][29]), out_sinfo=R.Tensor((1, 160, 14, 14), dtype="float32"))
            lv17 = R.call_tir(cls.fused_quantize9_dequantize9_transpose20, (lv16_1,), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv88 = R.call_tir(cls.conv2d14, (lv17, metadata["relax.expr.Constant"][30]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv18 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_quantize9_dequantize9_transpose20, (lv88, metadata["relax.expr.Constant"][31]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv94 = R.call_tir(cls.conv2d15, (lv18, metadata["relax.expr.Constant"][32]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv19 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv94, metadata["relax.expr.Constant"][33]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv100 = R.call_tir(cls.conv2d16, (lv19, metadata["relax.expr.Constant"][34]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv20 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv100, metadata["relax.expr.Constant"][35]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv106 = R.call_tir(cls.conv2d17, (lv20, metadata["relax.expr.Constant"][36]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv21 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_add12, (lv106, metadata["relax.expr.Constant"][37], lv16_1), out_sinfo=R.Tensor((1, 160, 14, 14), dtype="float32"))
            lv22_1 = R.call_tir(cls.fused_quantize9_dequantize9_transpose20, (lv21,), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv112 = R.call_tir(cls.conv2d14, (lv22_1, metadata["relax.expr.Constant"][38]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv23 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_quantize9_dequantize9_transpose20, (lv112, metadata["relax.expr.Constant"][39]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv118 = R.call_tir(cls.conv2d15, (lv23, metadata["relax.expr.Constant"][40]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv24 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv118, metadata["relax.expr.Constant"][41]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv124 = R.call_tir(cls.conv2d16, (lv24, metadata["relax.expr.Constant"][42]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv25 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv124, metadata["relax.expr.Constant"][43]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv130 = R.call_tir(cls.conv2d17, (lv25, metadata["relax.expr.Constant"][44]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv26 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_add12, (lv130, metadata["relax.expr.Constant"][45], lv21), out_sinfo=R.Tensor((1, 160, 14, 14), dtype="float32"))
            lv27 = R.call_tir(cls.fused_quantize9_dequantize9_transpose20, (lv26,), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv136 = R.call_tir(cls.conv2d14, (lv27, metadata["relax.expr.Constant"][46]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv28_1 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_quantize9_dequantize9_transpose20, (lv136, metadata["relax.expr.Constant"][47]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv142 = R.call_tir(cls.conv2d15, (lv28_1, metadata["relax.expr.Constant"][48]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv29 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv142, metadata["relax.expr.Constant"][49]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv148 = R.call_tir(cls.conv2d18, (lv29, metadata["relax.expr.Constant"][50]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv30 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv148, metadata["relax.expr.Constant"][51]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv154 = R.call_tir(cls.conv2d17, (lv30, metadata["relax.expr.Constant"][52]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv31 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_add12, (lv154, metadata["relax.expr.Constant"][53], lv26), out_sinfo=R.Tensor((1, 160, 14, 14), dtype="float32"))
            lv32 = R.call_tir(cls.fused_quantize9_dequantize9_transpose20, (lv31,), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv160 = R.call_tir(cls.conv2d14, (lv32, metadata["relax.expr.Constant"][54]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv33 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_quantize9_dequantize9_transpose20, (lv160, metadata["relax.expr.Constant"][55]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv166 = R.call_tir(cls.conv2d15, (lv33, metadata["relax.expr.Constant"][56]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv34_1 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv166, metadata["relax.expr.Constant"][57]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv172 = R.call_tir(cls.conv2d16, (lv34_1, metadata["relax.expr.Constant"][58]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv35 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv172, metadata["relax.expr.Constant"][59]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv178 = R.call_tir(cls.conv2d17, (lv35, metadata["relax.expr.Constant"][60]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv36 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_add12, (lv178, metadata["relax.expr.Constant"][61], lv31), out_sinfo=R.Tensor((1, 160, 14, 14), dtype="float32"))
            lv37 = R.call_tir(cls.fused_quantize9_dequantize9_transpose20, (lv36,), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv184 = R.call_tir(cls.conv2d14, (lv37, metadata["relax.expr.Constant"][62]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv38 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_quantize9_dequantize9_transpose20, (lv184, metadata["relax.expr.Constant"][63]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv190 = R.call_tir(cls.conv2d15, (lv38, metadata["relax.expr.Constant"][64]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv39 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv190, metadata["relax.expr.Constant"][65]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv196 = R.call_tir(cls.conv2d17, (lv39, metadata["relax.expr.Constant"][66]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv40_1 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_add12, (lv196, metadata["relax.expr.Constant"][67], lv36), out_sinfo=R.Tensor((1, 160, 14, 14), dtype="float32"))
            lv41 = R.call_tir(cls.fused_quantize9_dequantize9_transpose20, (lv40_1,), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv202 = R.call_tir(cls.conv2d19, (lv41, metadata["relax.expr.Constant"][68]), out_sinfo=R.Tensor((1, 14, 14, 320), dtype="float32"))
            lv42 = R.call_tir(cls.fused_transpose23_quantize11_dequantize11_add13_relu8_quantize11_dequantize11_transpose24, (lv202, metadata["relax.expr.Constant"][69]), out_sinfo=R.Tensor((1, 14, 14, 320), dtype="float32"))
            lv208 = R.call_tir(cls.conv2d20, (lv42, metadata["relax.expr.Constant"][70]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv43 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_add12, (lv208, metadata["relax.expr.Constant"][71], lv40_1), out_sinfo=R.Tensor((1, 160, 14, 14), dtype="float32"))
            lv44 = R.call_tir(cls.fused_quantize9_dequantize9_transpose20, (lv43,), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv214 = R.call_tir(cls.conv2d14, (lv44, metadata["relax.expr.Constant"][72]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv45 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_quantize9_dequantize9_transpose20, (lv214, metadata["relax.expr.Constant"][73]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv220 = R.call_tir(cls.conv2d15, (lv45, metadata["relax.expr.Constant"][74]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv46_1 = R.call_tir(cls.fused_transpose21_quantize10_dequantize10_add11_relu7_quantize10_dequantize10_transpose22, (lv220, metadata["relax.expr.Constant"][75]), out_sinfo=R.Tensor((1, 14, 14, 640), dtype="float32"))
            lv226 = R.call_tir(cls.conv2d17, (lv46_1, metadata["relax.expr.Constant"][76]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv47 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_add12_quantize9_dequantize9_transpose20, (lv226, metadata["relax.expr.Constant"][77], lv43), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv232 = R.call_tir(cls.conv2d21, (lv47, metadata["relax.expr.Constant"][78]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv48 = R.call_tir(cls.fused_transpose19_quantize9_dequantize9_add10_quantize9_dequantize9_transpose20, (lv232, metadata["relax.expr.Constant"][79]), out_sinfo=R.Tensor((1, 14, 14, 160), dtype="float32"))
            lv238 = R.call_tir(cls.conv2d22, (lv48, metadata["relax.expr.Constant"][80]), out_sinfo=R.Tensor((1, 14, 14, 960), dtype="float32"))
            lv49 = R.call_tir(cls.fused_transpose25_quantize12_dequantize12_add14_relu9_quantize12_dequantize12_transpose26, (lv238, metadata["relax.expr.Constant"][81]), out_sinfo=R.Tensor((1, 14, 14, 960), dtype="float32"))
            lv244 = R.call_tir(cls.conv2d23, (lv49, metadata["relax.expr.Constant"][82]), out_sinfo=R.Tensor((1, 7, 7, 960), dtype="float32"))
            lv50 = R.call_tir(cls.fused_transpose27_quantize13_dequantize13_add15_relu10_quantize13_dequantize13_transpose28, (lv244, metadata["relax.expr.Constant"][83]), out_sinfo=R.Tensor((1, 7, 7, 960), dtype="float32"))
            lv250 = R.call_tir(cls.conv2d24, (lv50, metadata["relax.expr.Constant"][84]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv51 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16, (lv250, metadata["relax.expr.Constant"][85]), out_sinfo=R.Tensor((1, 256, 7, 7), dtype="float32"))
            lv52_1 = R.call_tir(cls.fused_quantize14_dequantize14_transpose30, (lv51,), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv256 = R.call_tir(cls.conv2d25, (lv52_1, metadata["relax.expr.Constant"][86]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv53 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_quantize14_dequantize14_transpose30, (lv256, metadata["relax.expr.Constant"][87]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv262 = R.call_tir(cls.conv2d26, (lv53, metadata["relax.expr.Constant"][88]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv54 = R.call_tir(cls.fused_transpose31_quantize15_dequantize15_add17_relu11_quantize15_dequantize15_transpose32, (lv262, metadata["relax.expr.Constant"][89]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv268 = R.call_tir(cls.conv2d27, (lv54, metadata["relax.expr.Constant"][90]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv55 = R.call_tir(cls.fused_transpose31_quantize15_dequantize15_add17_relu11_quantize15_dequantize15_transpose32, (lv268, metadata["relax.expr.Constant"][91]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv274 = R.call_tir(cls.conv2d28, (lv55, metadata["relax.expr.Constant"][92]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv56 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_add18, (lv274, metadata["relax.expr.Constant"][93], lv51), out_sinfo=R.Tensor((1, 256, 7, 7), dtype="float32"))
            lv57 = R.call_tir(cls.fused_quantize14_dequantize14_transpose30, (lv56,), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv280 = R.call_tir(cls.conv2d29, (lv57, metadata["relax.expr.Constant"][94]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv58_1 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_quantize14_dequantize14_transpose30, (lv280, metadata["relax.expr.Constant"][95]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv286 = R.call_tir(cls.conv2d26, (lv58_1, metadata["relax.expr.Constant"][96]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv59 = R.call_tir(cls.fused_transpose31_quantize15_dequantize15_add17_relu11_quantize15_dequantize15_transpose32, (lv286, metadata["relax.expr.Constant"][97]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv292 = R.call_tir(cls.conv2d27, (lv59, metadata["relax.expr.Constant"][98]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv60 = R.call_tir(cls.fused_transpose31_quantize15_dequantize15_add17_relu11_quantize15_dequantize15_transpose32, (lv292, metadata["relax.expr.Constant"][99]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv298 = R.call_tir(cls.conv2d28, (lv60, metadata["relax.expr.Constant"][100]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv61 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_add18, (lv298, metadata["relax.expr.Constant"][101], lv56), out_sinfo=R.Tensor((1, 256, 7, 7), dtype="float32"))
            lv62 = R.call_tir(cls.fused_quantize14_dequantize14_transpose30, (lv61,), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv304 = R.call_tir(cls.conv2d29, (lv62, metadata["relax.expr.Constant"][102]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv63 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_quantize14_dequantize14_transpose30, (lv304, metadata["relax.expr.Constant"][103]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv310 = R.call_tir(cls.conv2d26, (lv63, metadata["relax.expr.Constant"][104]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv64_1 = R.call_tir(cls.fused_transpose31_quantize15_dequantize15_add17_relu11_quantize15_dequantize15_transpose32, (lv310, metadata["relax.expr.Constant"][105]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv316 = R.call_tir(cls.conv2d27, (lv64_1, metadata["relax.expr.Constant"][106]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv65 = R.call_tir(cls.fused_transpose31_quantize15_dequantize15_add17_relu11_quantize15_dequantize15_transpose32, (lv316, metadata["relax.expr.Constant"][107]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv322 = R.call_tir(cls.conv2d28, (lv65, metadata["relax.expr.Constant"][108]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv66 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_add18, (lv322, metadata["relax.expr.Constant"][109], lv61), out_sinfo=R.Tensor((1, 256, 7, 7), dtype="float32"))
            lv67 = R.call_tir(cls.fused_quantize14_dequantize14_transpose30, (lv66,), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv328 = R.call_tir(cls.conv2d26, (lv67, metadata["relax.expr.Constant"][110]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv68 = R.call_tir(cls.fused_transpose31_quantize15_dequantize15_add17_relu11_quantize15_dequantize15_transpose32, (lv328, metadata["relax.expr.Constant"][111]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv334 = R.call_tir(cls.conv2d28, (lv68, metadata["relax.expr.Constant"][112]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv69 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_add18, (lv334, metadata["relax.expr.Constant"][113], lv66), out_sinfo=R.Tensor((1, 256, 7, 7), dtype="float32"))
            lv70_1 = R.call_tir(cls.fused_quantize14_dequantize14_transpose30, (lv69,), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv340 = R.call_tir(cls.conv2d29, (lv70_1, metadata["relax.expr.Constant"][114]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv71 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_quantize14_dequantize14_transpose30, (lv340, metadata["relax.expr.Constant"][115]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv346 = R.call_tir(cls.conv2d26, (lv71, metadata["relax.expr.Constant"][116]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv72 = R.call_tir(cls.fused_transpose31_quantize15_dequantize15_add17_relu11_quantize15_dequantize15_transpose32, (lv346, metadata["relax.expr.Constant"][117]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv352 = R.call_tir(cls.conv2d28, (lv72, metadata["relax.expr.Constant"][118]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv73 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_add18, (lv352, metadata["relax.expr.Constant"][119], lv69), out_sinfo=R.Tensor((1, 256, 7, 7), dtype="float32"))
            lv74 = R.call_tir(cls.fused_quantize14_dequantize14_transpose30, (lv73,), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv358 = R.call_tir(cls.conv2d29, (lv74, metadata["relax.expr.Constant"][120]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv75 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_quantize14_dequantize14_transpose30, (lv358, metadata["relax.expr.Constant"][121]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv364 = R.call_tir(cls.conv2d30, (lv75, metadata["relax.expr.Constant"][122]), out_sinfo=R.Tensor((1, 7, 7, 512), dtype="float32"))
            lv76_1 = R.call_tir(cls.fused_transpose33_quantize16_dequantize16_add19_relu12_quantize16_dequantize16_transpose34, (lv364, metadata["relax.expr.Constant"][123]), out_sinfo=R.Tensor((1, 7, 7, 512), dtype="float32"))
            lv370 = R.call_tir(cls.conv2d31, (lv76_1, metadata["relax.expr.Constant"][124]), out_sinfo=R.Tensor((1, 7, 7, 512), dtype="float32"))
            lv77 = R.call_tir(cls.fused_transpose33_quantize16_dequantize16_add19_relu12_quantize16_dequantize16_transpose34, (lv370, metadata["relax.expr.Constant"][125]), out_sinfo=R.Tensor((1, 7, 7, 512), dtype="float32"))
            lv376 = R.call_tir(cls.conv2d32, (lv77, metadata["relax.expr.Constant"][126]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv78 = R.call_tir(cls.fused_transpose29_quantize14_dequantize14_add16_add18, (lv376, metadata["relax.expr.Constant"][127], lv73), out_sinfo=R.Tensor((1, 256, 7, 7), dtype="float32"))
            lv193 = R.call_tir(cls.transpose30, (lv78,), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv79 = R.call_tir(cls.fused_conv2d25_add20, (lv193, metadata["relax.expr.Constant"][128], metadata["relax.expr.Constant"][129]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv80 = R.call_tir(cls.fused_conv2d26_add21_relu13, (lv79, metadata["relax.expr.Constant"][130], metadata["relax.expr.Constant"][131]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv81 = R.call_tir(cls.fused_conv2d27_add21_relu13, (lv80, metadata["relax.expr.Constant"][132], metadata["relax.expr.Constant"][133]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv202_1 = R.call_tir(cls.transpose30, (lv78,), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv82_1 = R.call_tir(cls.fused_conv2d28_add20_add22, (lv81, metadata["relax.expr.Constant"][134], metadata["relax.expr.Constant"][135], lv202_1), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv83 = R.call_tir(cls.fused_conv2d26_add21_relu13, (lv82_1, metadata["relax.expr.Constant"][136], metadata["relax.expr.Constant"][137]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv84 = R.call_tir(cls.fused_conv2d28_add20_add22, (lv83, metadata["relax.expr.Constant"][138], metadata["relax.expr.Constant"][139], lv82_1), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv85 = R.call_tir(cls.fused_conv2d26_add21_relu13, (lv84, metadata["relax.expr.Constant"][140], metadata["relax.expr.Constant"][141]), out_sinfo=R.Tensor((1, 7, 7, 1024), dtype="float32"))
            lv86 = R.call_tir(cls.fused_conv2d28_add20_add22, (lv85, metadata["relax.expr.Constant"][142], metadata["relax.expr.Constant"][143], lv84), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv87 = R.call_tir(cls.fused_conv2d25_add20, (lv86, metadata["relax.expr.Constant"][144], metadata["relax.expr.Constant"][145]), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv88_1 = R.call_tir(cls.fused_conv2d30_add23_relu14, (lv87, metadata["relax.expr.Constant"][146], metadata["relax.expr.Constant"][147]), out_sinfo=R.Tensor((1, 7, 7, 512), dtype="float32"))
            lv89 = R.call_tir(cls.fused_conv2d32_add20_add22, (lv88_1, metadata["relax.expr.Constant"][148], metadata["relax.expr.Constant"][149], lv86), out_sinfo=R.Tensor((1, 7, 7, 256), dtype="float32"))
            lv90 = R.call_tir(cls.fused_conv2d33_add24_relu15, (lv89, metadata["relax.expr.Constant"][150], metadata["relax.expr.Constant"][151]), out_sinfo=R.Tensor((1, 7, 7, 960), dtype="float32"))
            lv283 = R.call_tir(cls.mean, (lv90,), out_sinfo=R.Tensor((1, 1, 1, 960), dtype="float32"))
            lv91 = R.call_tir(cls.fused_conv2d34_add25_relu16, (lv283, metadata["relax.expr.Constant"][152], metadata["relax.expr.Constant"][153]), out_sinfo=R.Tensor((1, 1, 1, 1280), dtype="float32"))
            lv92 = R.call_tir(cls.fused_transpose35_reshape, (lv91,), out_sinfo=R.Tensor((1, 1280), dtype="float32"))
            gv = R.call_tir(cls.fused_matmul_add26, (lv92, metadata["relax.expr.Constant"][154], metadata["relax.expr.Constant"][155]), out_sinfo=R.Tensor((1, 1000), dtype="float32"))
            R.output(gv)
        return gv

# Metadata omitted. Use show_meta=True in script() method to show it.