# from tvm.script import ir as I
# from tvm.script import tir as T
# from tvm.script import relax as R

@I.ir_module
class Module:
    @T.prim_func
    def add(lv: T.Buffer((T.int64(1), T.int64(32), T.int64(112), T.int64(112)), "float32"), lv1: T.Buffer((T.int64(1), T.int64(32), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(32), T.int64(112), T.int64(112)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(32), T.int64(112), T.int64(112)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv[v_ax0, v_ax1, v_ax2, v_ax3], lv1[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv[v_ax0, v_ax1, v_ax2, v_ax3] + lv1[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add1(lv4: T.Buffer((T.int64(1), T.int64(128), T.int64(56), T.int64(56)), "float32"), lv5: T.Buffer((T.int64(1), T.int64(128), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(128), T.int64(56), T.int64(56)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(128), T.int64(56), T.int64(56)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv4[v_ax0, v_ax1, v_ax2, v_ax3], lv5[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv4[v_ax0, v_ax1, v_ax2, v_ax3] + lv5[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add10(lv51: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), lv52: T.Buffer((T.int64(1), T.int64(160), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv51[v_ax0, v_ax1, v_ax2, v_ax3], lv52[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv51[v_ax0, v_ax1, v_ax2, v_ax3] + lv52[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add11(lv57: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32"), lv58: T.Buffer((T.int64(1), T.int64(640), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(640), T.int64(14), T.int64(14)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv57[v_ax0, v_ax1, v_ax2, v_ax3], lv58[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv57[v_ax0, v_ax1, v_ax2, v_ax3] + lv58[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add12(lv67: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), lv53: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv67[v_ax0, v_ax1, v_ax2, v_ax3], lv53[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv67[v_ax0, v_ax1, v_ax2, v_ax3] + lv53[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func
    def add13(lv125: T.Buffer((T.int64(1), T.int64(320), T.int64(14), T.int64(14)), "float32"), lv126: T.Buffer((T.int64(1), T.int64(320), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(320), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(320), T.int64(14), T.int64(14)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv125[v_ax0, v_ax1, v_ax2, v_ax3], lv126[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv125[v_ax0, v_ax1, v_ax2, v_ax3] + lv126[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add14(lv147: T.Buffer((T.int64(1), T.int64(960), T.int64(14), T.int64(14)), "float32"), lv148: T.Buffer((T.int64(1), T.int64(960), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(960), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(960), T.int64(14), T.int64(14)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv147[v_ax0, v_ax1, v_ax2, v_ax3], lv148[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv147[v_ax0, v_ax1, v_ax2, v_ax3] + lv148[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add15(lv151: T.Buffer((T.int64(1), T.int64(960), T.int64(7), T.int64(7)), "float32"), lv152: T.Buffer((T.int64(1), T.int64(960), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(960), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(960), T.int64(7), T.int64(7)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv151[v_ax0, v_ax1, v_ax2, v_ax3], lv152[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv151[v_ax0, v_ax1, v_ax2, v_ax3] + lv152[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add16(lv155: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), lv156: T.Buffer((T.int64(1), T.int64(256), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv155[v_ax0, v_ax1, v_ax2, v_ax3], lv156[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv155[v_ax0, v_ax1, v_ax2, v_ax3] + lv156[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add17(lv161: T.Buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "float32"), lv162: T.Buffer((T.int64(1), T.int64(1024), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv161[v_ax0, v_ax1, v_ax2, v_ax3], lv162[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv161[v_ax0, v_ax1, v_ax2, v_ax3] + lv162[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add18(lv171: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), lv157: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv171[v_ax0, v_ax1, v_ax2, v_ax3], lv157[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv171[v_ax0, v_ax1, v_ax2, v_ax3] + lv157[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func
    def add19(lv225: T.Buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)), "float32"), lv226: T.Buffer((T.int64(1), T.int64(512), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(512), T.int64(7), T.int64(7)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv225[v_ax0, v_ax1, v_ax2, v_ax3], lv226[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv225[v_ax0, v_ax1, v_ax2, v_ax3] + lv226[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add2(lv8: T.Buffer((T.int64(1), T.int64(48), T.int64(56), T.int64(56)), "float32"), lv9: T.Buffer((T.int64(1), T.int64(48), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(48), T.int64(56), T.int64(56)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(48), T.int64(56), T.int64(56)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv8[v_ax0, v_ax1, v_ax2, v_ax3], lv9[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv8[v_ax0, v_ax1, v_ax2, v_ax3] + lv9[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add20(lv284: T.Buffer((T.int64(1), T.int64(1280), T.int64(1), T.int64(1)), "float32"), lv285: T.Buffer((T.int64(1), T.int64(1280), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(1280), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1280), T.int64(1), T.int64(1)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv284[v_ax0, v_ax1, v_ax2, v_ax3], lv285[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv284[v_ax0, v_ax1, v_ax2, v_ax3] + lv285[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func
    def add21(lv290: T.Buffer((T.int64(1), T.int64(1000)), "float32"), B: T.Buffer((T.int64(1000),), "float32"), T_add: T.Buffer((T.int64(1), T.int64(1000)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(1000)):
            with T.sblock("T_add"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv290[v_ax0, v_ax1], B[v_ax1])
                T.writes(T_add[v_ax0, v_ax1])
                T_add[v_ax0, v_ax1] = lv290[v_ax0, v_ax1] + B[v_ax1]

    @T.prim_func
    def add3(lv14: T.Buffer((T.int64(1), T.int64(192), T.int64(56), T.int64(56)), "float32"), lv15: T.Buffer((T.int64(1), T.int64(192), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(192), T.int64(56), T.int64(56)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(192), T.int64(56), T.int64(56)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv14[v_ax0, v_ax1, v_ax2, v_ax3], lv15[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv14[v_ax0, v_ax1, v_ax2, v_ax3] + lv15[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add4(lv18: T.Buffer((T.int64(1), T.int64(192), T.int64(28), T.int64(28)), "float32"), lv19: T.Buffer((T.int64(1), T.int64(192), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(192), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(192), T.int64(28), T.int64(28)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv18[v_ax0, v_ax1, v_ax2, v_ax3], lv19[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv18[v_ax0, v_ax1, v_ax2, v_ax3] + lv19[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add5(lv22: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32"), lv23: T.Buffer((T.int64(1), T.int64(80), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(80), T.int64(28), T.int64(28)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv22[v_ax0, v_ax1, v_ax2, v_ax3], lv23[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv22[v_ax0, v_ax1, v_ax2, v_ax3] + lv23[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add6(lv28: T.Buffer((T.int64(1), T.int64(160), T.int64(28), T.int64(28)), "float32"), lv29: T.Buffer((T.int64(1), T.int64(160), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(160), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(160), T.int64(28), T.int64(28)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv28[v_ax0, v_ax1, v_ax2, v_ax3], lv29[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv28[v_ax0, v_ax1, v_ax2, v_ax3] + lv29[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add7(lv38: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32"), lv24: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(80), T.int64(28), T.int64(28)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv38[v_ax0, v_ax1, v_ax2, v_ax3], lv24[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv38[v_ax0, v_ax1, v_ax2, v_ax3] + lv24[v_ax0, v_ax1, v_ax2, v_ax3]

    @T.prim_func
    def add8(lv43: T.Buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)), "float32"), lv44: T.Buffer((T.int64(1), T.int64(480), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv43[v_ax0, v_ax1, v_ax2, v_ax3], lv44[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv43[v_ax0, v_ax1, v_ax2, v_ax3] + lv44[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def add9(lv47: T.Buffer((T.int64(1), T.int64(480), T.int64(14), T.int64(14)), "float32"), lv48: T.Buffer((T.int64(1), T.int64(480), T.int64(1), T.int64(1)), "float32"), T_add: T.Buffer((T.int64(1), T.int64(480), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(480), T.int64(14), T.int64(14)):
            with T.sblock("T_add"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv47[v_ax0, v_ax1, v_ax2, v_ax3], lv48[v_ax0, v_ax1, T.int64(0), T.int64(0)])
                T.writes(T_add[v_ax0, v_ax1, v_ax2, v_ax3])
                T_add[v_ax0, v_ax1, v_ax2, v_ax3] = lv47[v_ax0, v_ax1, v_ax2, v_ax3] + lv48[v_ax0, v_ax1, T.int64(0), T.int64(0)]

    @T.prim_func
    def conv2d(x: T.Buffer((T.int64(1), T.int64(3), T.int64(224), T.int64(224)), "float32"), B: T.Buffer((T.int64(32), T.int64(3), T.int64(3), T.int64(3)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(32), T.int64(112), T.int64(112)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(3), T.int64(226), T.int64(226)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(3), T.int64(226), T.int64(226)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(x[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i2 and v_i2 < T.int64(225) and T.int64(1) <= v_i3 and v_i3 < T.int64(225), x[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(32), T.int64(112), T.int64(112), T.int64(3), T.int64(3), T.int64(3)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d1(lv3: T.Buffer((T.int64(1), T.int64(32), T.int64(112), T.int64(112)), "float32"), B: T.Buffer((T.int64(128), T.int64(32), T.int64(3), T.int64(3)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(128), T.int64(56), T.int64(56)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(32), T.int64(114), T.int64(114)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(32), T.int64(114), T.int64(114)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv3[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i2 and v_i2 < T.int64(113) and T.int64(1) <= v_i3 and v_i3 < T.int64(113), lv3[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(128), T.int64(56), T.int64(56), T.int64(32), T.int64(3), T.int64(3)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d10(lv35: T.Buffer((T.int64(1), T.int64(160), T.int64(28), T.int64(28)), "float32"), B: T.Buffer((T.int64(80), T.int64(160), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(160), T.int64(28), T.int64(28)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(160), T.int64(28), T.int64(28)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv35[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv35[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(80), T.int64(28), T.int64(28), T.int64(160), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d11(lv42: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32"), B: T.Buffer((T.int64(480), T.int64(80), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(80), T.int64(28), T.int64(28)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv42[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv42[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28), T.int64(80), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d12(lv46: T.Buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)), "float32"), B: T.Buffer((T.int64(480), T.int64(1), T.int64(5), T.int64(5)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(480), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(480), T.int64(32), T.int64(32)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(480), T.int64(32), T.int64(32)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv46[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i2 and v_i2 < T.int64(30) and T.int64(2) <= v_i3 and v_i3 < T.int64(30), lv46[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(480), T.int64(14), T.int64(14), T.int64(1), T.int64(5), T.int64(5)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d13(lv50: T.Buffer((T.int64(1), T.int64(480), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(160), T.int64(480), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(480), T.int64(14), T.int64(14)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(480), T.int64(14), T.int64(14)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv50[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv50[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14), T.int64(480), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d14(lv53: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(160), T.int64(1), T.int64(3), T.int64(3)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(160), T.int64(16), T.int64(16)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(160), T.int64(16), T.int64(16)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv53[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i2 and v_i2 < T.int64(15) and T.int64(1) <= v_i3 and v_i3 < T.int64(15), lv53[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14), T.int64(1), T.int64(3), T.int64(3)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d15(lv56: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(640), T.int64(160), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv56[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv56[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(640), T.int64(14), T.int64(14), T.int64(160), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d16(lv60: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(640), T.int64(1), T.int64(3), T.int64(3)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(640), T.int64(16), T.int64(16)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(640), T.int64(16), T.int64(16)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv60[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i2 and v_i2 < T.int64(15) and T.int64(1) <= v_i3 and v_i3 < T.int64(15), lv60[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(640), T.int64(14), T.int64(14), T.int64(1), T.int64(3), T.int64(3)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d17(lv64: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(160), T.int64(640), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(640), T.int64(14), T.int64(14)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv64[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv64[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14), T.int64(640), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d18(lv90: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(640), T.int64(1), T.int64(5), T.int64(5)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(640), T.int64(18), T.int64(18)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(640), T.int64(18), T.int64(18)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv90[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i2 and v_i2 < T.int64(16) and T.int64(2) <= v_i3 and v_i3 < T.int64(16), lv90[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(640), T.int64(14), T.int64(14), T.int64(1), T.int64(5), T.int64(5)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d19(lv124: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(320), T.int64(160), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(320), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv124[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv124[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(320), T.int64(14), T.int64(14), T.int64(160), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d2(lv7: T.Buffer((T.int64(1), T.int64(128), T.int64(56), T.int64(56)), "float32"), B: T.Buffer((T.int64(48), T.int64(128), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(48), T.int64(56), T.int64(56)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(128), T.int64(56), T.int64(56)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(128), T.int64(56), T.int64(56)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv7[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv7[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(48), T.int64(56), T.int64(56), T.int64(128), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d20(lv128: T.Buffer((T.int64(1), T.int64(320), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(160), T.int64(320), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(320), T.int64(14), T.int64(14)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(320), T.int64(14), T.int64(14)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv128[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv128[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14), T.int64(320), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d21(lv143: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(160), T.int64(1), T.int64(5), T.int64(5)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(160), T.int64(18), T.int64(18)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(160), T.int64(18), T.int64(18)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv143[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i2 and v_i2 < T.int64(16) and T.int64(2) <= v_i3 and v_i3 < T.int64(16), lv143[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14), T.int64(1), T.int64(5), T.int64(5)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d22(lv146: T.Buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(960), T.int64(160), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(960), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(160), T.int64(14), T.int64(14)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(160), T.int64(14), T.int64(14)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv146[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv146[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(960), T.int64(14), T.int64(14), T.int64(160), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d23(lv150: T.Buffer((T.int64(1), T.int64(960), T.int64(14), T.int64(14)), "float32"), B: T.Buffer((T.int64(960), T.int64(1), T.int64(5), T.int64(5)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(960), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(960), T.int64(18), T.int64(18)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(960), T.int64(18), T.int64(18)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv150[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i2 and v_i2 < T.int64(16) and T.int64(2) <= v_i3 and v_i3 < T.int64(16), lv150[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(960), T.int64(7), T.int64(7), T.int64(1), T.int64(5), T.int64(5)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d24(lv154: T.Buffer((T.int64(1), T.int64(960), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(256), T.int64(960), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(960), T.int64(7), T.int64(7)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(960), T.int64(7), T.int64(7)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv154[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv154[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7), T.int64(960), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d25(lv157: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(256), T.int64(1), T.int64(5), T.int64(5)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(11), T.int64(11)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(256), T.int64(11), T.int64(11)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv157[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i2 and v_i2 < T.int64(9) and T.int64(2) <= v_i3 and v_i3 < T.int64(9), lv157[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7), T.int64(1), T.int64(5), T.int64(5)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d26(lv160: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(1024), T.int64(256), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv160[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv160[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7), T.int64(256), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d27(lv164: T.Buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(1024), T.int64(1), T.int64(5), T.int64(5)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(1024), T.int64(11), T.int64(11)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1024), T.int64(11), T.int64(11)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv164[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i2 and v_i2 < T.int64(9) and T.int64(2) <= v_i3 and v_i3 < T.int64(9), lv164[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7), T.int64(1), T.int64(5), T.int64(5)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d28(lv168: T.Buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(256), T.int64(1024), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv168[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv168[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7), T.int64(1024), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d29(lv172: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(256), T.int64(1), T.int64(3), T.int64(3)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(9), T.int64(9)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(256), T.int64(9), T.int64(9)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv172[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i2 and v_i2 < T.int64(8) and T.int64(1) <= v_i3 and v_i3 < T.int64(8), lv172[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7), T.int64(1), T.int64(3), T.int64(3)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d3(lv10: T.Buffer((T.int64(1), T.int64(48), T.int64(56), T.int64(56)), "float32"), B: T.Buffer((T.int64(48), T.int64(1), T.int64(3), T.int64(3)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(48), T.int64(56), T.int64(56)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(48), T.int64(58), T.int64(58)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(48), T.int64(58), T.int64(58)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv10[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i2 and v_i2 < T.int64(57) and T.int64(1) <= v_i3 and v_i3 < T.int64(57), lv10[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(48), T.int64(56), T.int64(56), T.int64(1), T.int64(3), T.int64(3)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d30(lv224: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(512), T.int64(256), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv224[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv224[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(512), T.int64(7), T.int64(7), T.int64(256), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d31(lv228: T.Buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(512), T.int64(1), T.int64(5), T.int64(5)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(512), T.int64(11), T.int64(11)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(512), T.int64(11), T.int64(11)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv228[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i2 and v_i2 < T.int64(9) and T.int64(2) <= v_i3 and v_i3 < T.int64(9), lv228[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(512), T.int64(7), T.int64(7), T.int64(1), T.int64(5), T.int64(5)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d32(lv232: T.Buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(256), T.int64(512), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(512), T.int64(7), T.int64(7)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv232[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv232[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7), T.int64(512), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d33(lv278: T.Buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)), "float32"), B: T.Buffer((T.int64(960), T.int64(256), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(960), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(256), T.int64(7), T.int64(7)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(256), T.int64(7), T.int64(7)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv278[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv278[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(960), T.int64(7), T.int64(7), T.int64(256), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d34(lv283: T.Buffer((T.int64(1), T.int64(960), T.int64(1), T.int64(1)), "float32"), B: T.Buffer((T.int64(1280), T.int64(960), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(1280), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(960), T.int64(1), T.int64(1)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(960), T.int64(1), T.int64(1)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv283[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv283[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(1280), T.int64(1), T.int64(1), T.int64(960), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d4(lv13: T.Buffer((T.int64(1), T.int64(48), T.int64(56), T.int64(56)), "float32"), B: T.Buffer((T.int64(192), T.int64(48), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(192), T.int64(56), T.int64(56)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(48), T.int64(56), T.int64(56)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(48), T.int64(56), T.int64(56)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv13[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv13[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(192), T.int64(56), T.int64(56), T.int64(48), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d5(lv17: T.Buffer((T.int64(1), T.int64(192), T.int64(56), T.int64(56)), "float32"), B: T.Buffer((T.int64(192), T.int64(1), T.int64(5), T.int64(5)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(192), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(192), T.int64(60), T.int64(60)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(192), T.int64(60), T.int64(60)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv17[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(2) <= v_i2 and v_i2 < T.int64(58) and T.int64(2) <= v_i3 and v_i3 < T.int64(58), lv17[v_i0, v_i1, v_i2 - T.int64(2), v_i3 - T.int64(2)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(192), T.int64(28), T.int64(28), T.int64(1), T.int64(5), T.int64(5)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy * T.int64(2) + v_ry, v_xx * T.int64(2) + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d6(lv21: T.Buffer((T.int64(1), T.int64(192), T.int64(28), T.int64(28)), "float32"), B: T.Buffer((T.int64(80), T.int64(192), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(192), T.int64(28), T.int64(28)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(192), T.int64(28), T.int64(28)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv21[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv21[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(80), T.int64(28), T.int64(28), T.int64(192), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d7(lv24: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32"), B: T.Buffer((T.int64(80), T.int64(1), T.int64(3), T.int64(3)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(80), T.int64(30), T.int64(30)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(80), T.int64(30), T.int64(30)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv24[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i2 and v_i2 < T.int64(29) and T.int64(1) <= v_i3 and v_i3 < T.int64(29), lv24[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(80), T.int64(28), T.int64(28), T.int64(1), T.int64(3), T.int64(3)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d8(lv27: T.Buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)), "float32"), B: T.Buffer((T.int64(160), T.int64(80), T.int64(1), T.int64(1)), "float32"), conv2d_nchw: T.Buffer((T.int64(1), T.int64(160), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(80), T.int64(28), T.int64(28)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(80), T.int64(28), T.int64(28)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv27[v_i0, v_i1, v_i2, v_i3])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = lv27[v_i0, v_i1, v_i2, v_i3]
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(160), T.int64(28), T.int64(28), T.int64(80), T.int64(1), T.int64(1)):
            with T.sblock("conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def conv2d9(lv31: T.Buffer((T.int64(1), T.int64(160), T.int64(28), T.int64(28)), "float32"), B: T.Buffer((T.int64(160), T.int64(1), T.int64(3), T.int64(3)), "float32"), group_conv2d_nchw: T.Buffer((T.int64(1), T.int64(160), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        pad_temp = T.sblock_alloc_buffer((T.int64(1), T.int64(160), T.int64(30), T.int64(30)))
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(160), T.int64(30), T.int64(30)):
            with T.sblock("pad_temp"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv31[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)])
                T.writes(pad_temp[v_i0, v_i1, v_i2, v_i3])
                pad_temp[v_i0, v_i1, v_i2, v_i3] = T.if_then_else(T.int64(1) <= v_i2 and v_i2 < T.int64(29) and T.int64(1) <= v_i3 and v_i3 < T.int64(29), lv31[v_i0, v_i1, v_i2 - T.int64(1), v_i3 - T.int64(1)], T.float32(0.0))
        for nn, ff, yy, xx, rc, ry, rx in T.grid(T.int64(1), T.int64(160), T.int64(28), T.int64(28), T.int64(1), T.int64(3), T.int64(3)):
            with T.sblock("group_conv2d_nchw"):
                v_nn, v_ff, v_yy, v_xx, v_rc, v_ry, v_rx = T.axis.remap("SSSSRRR", [nn, ff, yy, xx, rc, ry, rx])
                T.reads(pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx], B[v_ff, v_rc, v_ry, v_rx])
                T.writes(group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx])
                with T.init():
                    group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = T.float32(0.0)
                group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] = group_conv2d_nchw[v_nn, v_ff, v_yy, v_xx] + pad_temp[v_nn, v_ff + v_rc, v_yy + v_ry, v_xx + v_rx] * B[v_ff, v_rc, v_ry, v_rx]

    @T.prim_func
    def matmul(lv288: T.Buffer((T.int64(1), T.int64(1280)), "float32"), lv289: T.Buffer((T.int64(1280), T.int64(1000)), "float32"), matmul: T.Buffer((T.int64(1), T.int64(1000)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, k in T.grid(T.int64(1), T.int64(1000), T.int64(1280)):
            with T.sblock("matmul"):
                v_i0, v_i1, v_k = T.axis.remap("SSR", [i0, i1, k])
                T.reads(lv288[v_i0, v_k], lv289[v_k, v_i1])
                T.writes(matmul[v_i0, v_i1])
                with T.init():
                    matmul[v_i0, v_i1] = T.float32(0.0)
                matmul[v_i0, v_i1] = matmul[v_i0, v_i1] + lv288[v_i0, v_k] * lv289[v_k, v_i1]

    @T.prim_func
    def mean(lv282: T.Buffer((T.int64(1), T.int64(960), T.int64(7), T.int64(7)), "float32"), T_divide: T.Buffer((T.int64(1), T.int64(960), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        lv282_red = T.sblock_alloc_buffer((T.int64(1), T.int64(960), T.int64(1), T.int64(1)))
        for ax0, ax1, ax2, ax3, k2, k3 in T.grid(T.int64(1), T.int64(960), T.int64(1), T.int64(1), T.int64(7), T.int64(7)):
            with T.sblock("lv282_red"):
                v_ax0, v_ax1, v_ax2, v_ax3, v_k2, v_k3 = T.axis.remap("SSSSRR", [ax0, ax1, ax2, ax3, k2, k3])
                T.reads(lv282[v_ax0, v_ax1, v_k2, v_k3])
                T.writes(lv282_red[v_ax0, v_ax1, v_ax2, v_ax3])
                with T.init():
                    lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] = T.float32(0.0)
                lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] = lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] + lv282[v_ax0, v_ax1, v_k2, v_k3]
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(960), T.int64(1), T.int64(1)):
            with T.sblock("T_divide"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(lv282_red[v_ax0, v_ax1, v_ax2, v_ax3])
                T.writes(T_divide[v_ax0, v_ax1, v_ax2, v_ax3])
                T_divide[v_ax0, v_ax1, v_ax2, v_ax3] = lv282_red[v_ax0, v_ax1, v_ax2, v_ax3] / T.float32(49.0)

    @T.prim_func
    def relu(lv2: T.Buffer((T.int64(1), T.int64(32), T.int64(112), T.int64(112)), "float32"), compute: T.Buffer((T.int64(1), T.int64(32), T.int64(112), T.int64(112)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(32), T.int64(112), T.int64(112)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv2[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv2[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu1(lv6: T.Buffer((T.int64(1), T.int64(128), T.int64(56), T.int64(56)), "float32"), compute: T.Buffer((T.int64(1), T.int64(128), T.int64(56), T.int64(56)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(128), T.int64(56), T.int64(56)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv6[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv6[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu10(lv153: T.Buffer((T.int64(1), T.int64(960), T.int64(7), T.int64(7)), "float32"), compute: T.Buffer((T.int64(1), T.int64(960), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(960), T.int64(7), T.int64(7)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv153[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv153[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu11(lv163: T.Buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "float32"), compute: T.Buffer((T.int64(1), T.int64(1024), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1024), T.int64(7), T.int64(7)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv163[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv163[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu12(lv227: T.Buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)), "float32"), compute: T.Buffer((T.int64(1), T.int64(512), T.int64(7), T.int64(7)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(512), T.int64(7), T.int64(7)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv227[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv227[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu13(lv286: T.Buffer((T.int64(1), T.int64(1280), T.int64(1), T.int64(1)), "float32"), compute: T.Buffer((T.int64(1), T.int64(1280), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(1280), T.int64(1), T.int64(1)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv286[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv286[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu2(lv16: T.Buffer((T.int64(1), T.int64(192), T.int64(56), T.int64(56)), "float32"), compute: T.Buffer((T.int64(1), T.int64(192), T.int64(56), T.int64(56)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(192), T.int64(56), T.int64(56)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv16[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv16[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu3(lv20: T.Buffer((T.int64(1), T.int64(192), T.int64(28), T.int64(28)), "float32"), compute: T.Buffer((T.int64(1), T.int64(192), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(192), T.int64(28), T.int64(28)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv20[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv20[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu4(lv30: T.Buffer((T.int64(1), T.int64(160), T.int64(28), T.int64(28)), "float32"), compute: T.Buffer((T.int64(1), T.int64(160), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(160), T.int64(28), T.int64(28)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv30[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv30[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu5(lv45: T.Buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)), "float32"), compute: T.Buffer((T.int64(1), T.int64(480), T.int64(28), T.int64(28)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(480), T.int64(28), T.int64(28)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv45[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv45[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu6(lv49: T.Buffer((T.int64(1), T.int64(480), T.int64(14), T.int64(14)), "float32"), compute: T.Buffer((T.int64(1), T.int64(480), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(480), T.int64(14), T.int64(14)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv49[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv49[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu7(lv59: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32"), compute: T.Buffer((T.int64(1), T.int64(640), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(640), T.int64(14), T.int64(14)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv59[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv59[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu8(lv127: T.Buffer((T.int64(1), T.int64(320), T.int64(14), T.int64(14)), "float32"), compute: T.Buffer((T.int64(1), T.int64(320), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(320), T.int64(14), T.int64(14)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv127[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv127[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def relu9(lv149: T.Buffer((T.int64(1), T.int64(960), T.int64(14), T.int64(14)), "float32"), compute: T.Buffer((T.int64(1), T.int64(960), T.int64(14), T.int64(14)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for i0, i1, i2, i3 in T.grid(T.int64(1), T.int64(960), T.int64(14), T.int64(14)):
            with T.sblock("compute"):
                v_i0, v_i1, v_i2, v_i3 = T.axis.remap("SSSS", [i0, i1, i2, i3])
                T.reads(lv149[v_i0, v_i1, v_i2, v_i3])
                T.writes(compute[v_i0, v_i1, v_i2, v_i3])
                compute[v_i0, v_i1, v_i2, v_i3] = T.max(lv149[v_i0, v_i1, v_i2, v_i3], T.float32(0.0))

    @T.prim_func
    def reshape(A: T.Buffer((T.int64(32),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(32), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(32), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(32)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(32)]

    @T.prim_func
    def reshape1(A: T.Buffer((T.int64(128),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(128), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(128), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(128)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(128)]

    @T.prim_func
    def reshape10(A: T.Buffer((T.int64(256),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(256), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(256), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(256)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(256)]

    @T.prim_func
    def reshape11(A: T.Buffer((T.int64(1024),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(1024), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1024), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(1024)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(1024)]

    @T.prim_func
    def reshape12(A: T.Buffer((T.int64(512),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(512), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(512), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(512)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(512)]

    @T.prim_func
    def reshape13(A: T.Buffer((T.int64(1280),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(1280), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(1280), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(1280)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(1280)]

    @T.prim_func
    def reshape14(lv287: T.Buffer((T.int64(1), T.int64(1280), T.int64(1), T.int64(1)), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(1280)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1), T.int64(1280)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(lv287[T.int64(0), v_ax1 % T.int64(1280), T.int64(0), T.int64(0)])
                T.writes(T_reshape[v_ax0, v_ax1])
                T_reshape[v_ax0, v_ax1] = lv287[T.int64(0), v_ax1 % T.int64(1280), T.int64(0), T.int64(0)]

    @T.prim_func
    def reshape2(A: T.Buffer((T.int64(48),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(48), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(48), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(48)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(48)]

    @T.prim_func
    def reshape3(A: T.Buffer((T.int64(192),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(192), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(192), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(192)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(192)]

    @T.prim_func
    def reshape4(A: T.Buffer((T.int64(80),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(80), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(80), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(80)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(80)]

    @T.prim_func
    def reshape5(A: T.Buffer((T.int64(160),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(160), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(160), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(160)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(160)]

    @T.prim_func
    def reshape6(A: T.Buffer((T.int64(480),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(480), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(480), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(480)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(480)]

    @T.prim_func
    def reshape7(A: T.Buffer((T.int64(640),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(640), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(640), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(640)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(640)]

    @T.prim_func
    def reshape8(A: T.Buffer((T.int64(320),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(320), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(320), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(320)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(320)]

    @T.prim_func
    def reshape9(A: T.Buffer((T.int64(960),), "float32"), T_reshape: T.Buffer((T.int64(1), T.int64(960), T.int64(1), T.int64(1)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1, ax2, ax3 in T.grid(T.int64(1), T.int64(960), T.int64(1), T.int64(1)):
            with T.sblock("T_reshape"):
                v_ax0, v_ax1, v_ax2, v_ax3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                T.reads(A[(v_ax1 + v_ax2 + v_ax3) % T.int64(960)])
                T.writes(T_reshape[v_ax0, v_ax1, v_ax2, v_ax3])
                T_reshape[v_ax0, v_ax1, v_ax2, v_ax3] = A[(v_ax1 + v_ax2 + v_ax3) % T.int64(960)]

    @T.prim_func
    def transpose(A: T.Buffer((T.int64(1000), T.int64(1280)), "float32"), T_transpose: T.Buffer((T.int64(1280), T.int64(1000)), "float32")):
        T.func_attr({"tir.noalias": True})
        # with T.sblock("root"):
        for ax0, ax1 in T.grid(T.int64(1280), T.int64(1000)):
            with T.sblock("T_transpose"):
                v_ax0, v_ax1 = T.axis.remap("SS", [ax0, ax1])
                T.reads(A[v_ax1, v_ax0])
                T.writes(T_transpose[v_ax0, v_ax1])
                T_transpose[v_ax0, v_ax1] = A[v_ax1, v_ax0]

    @R.function
    def main(x: R.Tensor((1, 3, 224, 224), dtype="float32")) -> R.Tensor((1, 1000), dtype="float32"):
        R.func_attr({"num_input": 1, "relax.force_pure": True})
        cls = Module
        shape_heap: R.Object = R.null_value()
        R.call_packed("vm.builtin.check_tensor_info", x, R.prim_value(4), R.dtype("float32"), R.str("ErrorContext(fn=main, loc=param[0], param=x, annotation=R.Tensor((1, 3, 224, 224), dtype=\"float32\")) "), sinfo_args=(R.Tuple,))
        R.call_packed("vm.builtin.match_shape", x, shape_heap, R.prim_value(4), R.prim_value(0), R.prim_value(1), R.prim_value(0), R.prim_value(3), R.prim_value(0), R.prim_value(224), R.prim_value(0), R.prim_value(224), R.str("ErrorContext(fn=main, loc=param[0], param=x, annotation=R.Tensor((1, 3, 224, 224), dtype=\"float32\")) "), sinfo_args=(R.Tuple,))
        storage: R.Object = R.vm.alloc_storage(R.shape([5120000]), R.prim_value(0), R.dtype("uint8"), R.str("global"))
        alloc: R.Tensor((1, 32, 112, 112), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 32, 112, 112]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d(x, metadata["relax.expr.Constant"][0], alloc)
        lv1: R.Tensor((1, 32, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][1], R.shape([1, 32, 1, 1]), sinfo_args=(R.Tensor((1, 32, 1, 1), dtype="float32"),))
        storage1: R.Object = R.vm.alloc_storage(R.shape([2408448]), R.prim_value(0), R.dtype("uint8"), R.str("global"))
        alloc1: R.Tensor((1, 32, 112, 112), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 32, 112, 112]), R.dtype("float32"), R.prim_value(0))
        cls.add(alloc, lv1, alloc1)
        R.vm.kill_object(alloc)
        R.vm.kill_object(lv1)
        alloc2: R.Tensor((1, 32, 112, 112), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 32, 112, 112]), R.dtype("float32"), R.prim_value(0))
        cls.relu(alloc1, alloc2)
        R.vm.kill_object(alloc1)
        alloc3: R.Tensor((1, 128, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 128, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d1(alloc2, metadata["relax.expr.Constant"][2], alloc3)
        R.vm.kill_object(alloc2)
        lv5: R.Tensor((1, 128, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][3], R.shape([1, 128, 1, 1]), sinfo_args=(R.Tensor((1, 128, 1, 1), dtype="float32"),))
        alloc4: R.Tensor((1, 128, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 128, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.add1(alloc3, lv5, alloc4)
        R.vm.kill_object(alloc3)
        R.vm.kill_object(lv5)
        alloc5: R.Tensor((1, 128, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 128, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.relu1(alloc4, alloc5)
        R.vm.kill_object(alloc4)
        alloc6: R.Tensor((1, 48, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 48, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d2(alloc5, metadata["relax.expr.Constant"][4], alloc6)
        R.vm.kill_object(alloc5)
        lv9: R.Tensor((1, 48, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][5], R.shape([1, 48, 1, 1]), sinfo_args=(R.Tensor((1, 48, 1, 1), dtype="float32"),))
        alloc7: R.Tensor((1, 48, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 48, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.add2(alloc6, lv9, alloc7)
        R.vm.kill_object(alloc6)
        R.vm.kill_object(lv9)
        alloc8: R.Tensor((1, 48, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 48, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d3(alloc7, metadata["relax.expr.Constant"][6], alloc8)
        R.vm.kill_object(alloc7)
        lv12: R.Tensor((1, 48, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][7], R.shape([1, 48, 1, 1]), sinfo_args=(R.Tensor((1, 48, 1, 1), dtype="float32"),))
        alloc9: R.Tensor((1, 48, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 48, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.add2(alloc8, lv12, alloc9)
        R.vm.kill_object(alloc8)
        R.vm.kill_object(lv12)
        alloc10: R.Tensor((1, 192, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 192, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d4(alloc9, metadata["relax.expr.Constant"][8], alloc10)
        R.vm.kill_object(alloc9)
        lv15: R.Tensor((1, 192, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][9], R.shape([1, 192, 1, 1]), sinfo_args=(R.Tensor((1, 192, 1, 1), dtype="float32"),))
        alloc11: R.Tensor((1, 192, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 192, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.add3(alloc10, lv15, alloc11)
        R.vm.kill_object(alloc10)
        R.vm.kill_object(lv15)
        alloc12: R.Tensor((1, 192, 56, 56), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 192, 56, 56]), R.dtype("float32"), R.prim_value(0))
        cls.relu2(alloc11, alloc12)
        R.vm.kill_object(alloc11)
        alloc13: R.Tensor((1, 192, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 192, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d5(alloc12, metadata["relax.expr.Constant"][10], alloc13)
        R.vm.kill_object(alloc12)
        lv19: R.Tensor((1, 192, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][11], R.shape([1, 192, 1, 1]), sinfo_args=(R.Tensor((1, 192, 1, 1), dtype="float32"),))
        alloc14: R.Tensor((1, 192, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 192, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.add4(alloc13, lv19, alloc14)
        R.vm.kill_object(alloc13)
        R.vm.kill_object(lv19)
        alloc15: R.Tensor((1, 192, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 192, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.relu3(alloc14, alloc15)
        R.vm.kill_object(alloc14)
        alloc16: R.Tensor((1, 80, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 80, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d6(alloc15, metadata["relax.expr.Constant"][12], alloc16)
        R.vm.kill_object(alloc15)
        lv23: R.Tensor((1, 80, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][13], R.shape([1, 80, 1, 1]), sinfo_args=(R.Tensor((1, 80, 1, 1), dtype="float32"),))
        alloc17: R.Tensor((1, 80, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 80, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.add5(alloc16, lv23, alloc17)
        R.vm.kill_object(alloc16)
        R.vm.kill_object(lv23)
        alloc18: R.Tensor((1, 80, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 80, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d7(alloc17, metadata["relax.expr.Constant"][14], alloc18)
        lv26: R.Tensor((1, 80, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][15], R.shape([1, 80, 1, 1]), sinfo_args=(R.Tensor((1, 80, 1, 1), dtype="float32"),))
        storage2: R.Object = R.vm.alloc_storage(R.shape([501760]), R.prim_value(0), R.dtype("uint8"), R.str("global"))
        alloc19: R.Tensor((1, 80, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 80, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.add5(alloc18, lv26, alloc19)
        R.vm.kill_object(alloc18)
        R.vm.kill_object(lv26)
        alloc20: R.Tensor((1, 160, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 160, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d8(alloc19, metadata["relax.expr.Constant"][16], alloc20)
        R.vm.kill_object(alloc19)
        lv29: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][17], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc21: R.Tensor((1, 160, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.add6(alloc20, lv29, alloc21)
        R.vm.kill_object(alloc20)
        R.vm.kill_object(lv29)
        alloc22: R.Tensor((1, 160, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 160, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.relu4(alloc21, alloc22)
        R.vm.kill_object(alloc21)
        alloc23: R.Tensor((1, 160, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d9(alloc22, metadata["relax.expr.Constant"][18], alloc23)
        R.vm.kill_object(alloc22)
        lv33: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][19], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc24: R.Tensor((1, 160, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 160, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.add6(alloc23, lv33, alloc24)
        R.vm.kill_object(alloc23)
        R.vm.kill_object(lv33)
        alloc25: R.Tensor((1, 160, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.relu4(alloc24, alloc25)
        R.vm.kill_object(alloc24)
        alloc26: R.Tensor((1, 80, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 80, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d10(alloc25, metadata["relax.expr.Constant"][20], alloc26)
        R.vm.kill_object(alloc25)
        lv37: R.Tensor((1, 80, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][21], R.shape([1, 80, 1, 1]), sinfo_args=(R.Tensor((1, 80, 1, 1), dtype="float32"),))
        alloc27: R.Tensor((1, 80, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 80, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.add5(alloc26, lv37, alloc27)
        R.vm.kill_object(alloc26)
        R.vm.kill_object(lv37)
        alloc28: R.Tensor((1, 80, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 80, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.add7(alloc27, alloc17, alloc28)
        R.vm.kill_object(alloc17)
        R.vm.kill_object(alloc27)
        alloc29: R.Tensor((1, 80, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 80, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d7(alloc28, metadata["relax.expr.Constant"][22], alloc29)
        R.vm.kill_object(alloc28)
        lv41: R.Tensor((1, 80, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][23], R.shape([1, 80, 1, 1]), sinfo_args=(R.Tensor((1, 80, 1, 1), dtype="float32"),))
        alloc30: R.Tensor((1, 80, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 80, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.add5(alloc29, lv41, alloc30)
        R.vm.kill_object(alloc29)
        R.vm.kill_object(lv41)
        alloc31: R.Tensor((1, 480, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 480, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d11(alloc30, metadata["relax.expr.Constant"][24], alloc31)
        R.vm.kill_object(alloc30)
        lv44: R.Tensor((1, 480, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][25], R.shape([1, 480, 1, 1]), sinfo_args=(R.Tensor((1, 480, 1, 1), dtype="float32"),))
        alloc32: R.Tensor((1, 480, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 480, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.add8(alloc31, lv44, alloc32)
        R.vm.kill_object(alloc31)
        R.vm.kill_object(lv44)
        alloc33: R.Tensor((1, 480, 28, 28), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 480, 28, 28]), R.dtype("float32"), R.prim_value(0))
        cls.relu5(alloc32, alloc33)
        R.vm.kill_object(alloc32)
        alloc34: R.Tensor((1, 480, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 480, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d12(alloc33, metadata["relax.expr.Constant"][26], alloc34)
        R.vm.kill_object(alloc33)
        lv48: R.Tensor((1, 480, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][27], R.shape([1, 480, 1, 1]), sinfo_args=(R.Tensor((1, 480, 1, 1), dtype="float32"),))
        alloc35: R.Tensor((1, 480, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 480, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add9(alloc34, lv48, alloc35)
        R.vm.kill_object(alloc34)
        R.vm.kill_object(lv48)
        alloc36: R.Tensor((1, 480, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 480, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu6(alloc35, alloc36)
        R.vm.kill_object(alloc35)
        storage3: R.Object = R.vm.alloc_storage(R.shape([125440]), R.prim_value(0), R.dtype("uint8"), R.str("global"))
        alloc37: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d13(alloc36, metadata["relax.expr.Constant"][28], alloc37)
        R.vm.kill_object(alloc36)
        lv52: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][29], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc38: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc37, lv52, alloc38)
        R.vm.kill_object(alloc37)
        R.vm.kill_object(lv52)
        alloc39: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d14(alloc38, metadata["relax.expr.Constant"][30], alloc39)
        lv55: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][31], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        storage4: R.Object = R.vm.alloc_storage(R.shape([125440]), R.prim_value(0), R.dtype("uint8"), R.str("global"))
        alloc40: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc39, lv55, alloc40)
        R.vm.kill_object(alloc39)
        R.vm.kill_object(lv55)
        alloc41: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d15(alloc40, metadata["relax.expr.Constant"][32], alloc41)
        R.vm.kill_object(alloc40)
        lv58: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][33], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc42: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc41, lv58, alloc42)
        R.vm.kill_object(alloc41)
        R.vm.kill_object(lv58)
        alloc43: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc42, alloc43)
        R.vm.kill_object(alloc42)
        alloc44: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d16(alloc43, metadata["relax.expr.Constant"][34], alloc44)
        R.vm.kill_object(alloc43)
        lv62: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][35], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc45: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc44, lv62, alloc45)
        R.vm.kill_object(alloc44)
        R.vm.kill_object(lv62)
        alloc46: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc45, alloc46)
        R.vm.kill_object(alloc45)
        alloc47: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d17(alloc46, metadata["relax.expr.Constant"][36], alloc47)
        R.vm.kill_object(alloc46)
        lv66: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][37], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc48: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc47, lv66, alloc48)
        R.vm.kill_object(alloc47)
        R.vm.kill_object(lv66)
        alloc49: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add12(alloc48, alloc38, alloc49)
        R.vm.kill_object(alloc38)
        R.vm.kill_object(alloc48)
        alloc50: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d14(alloc49, metadata["relax.expr.Constant"][38], alloc50)
        lv70: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][39], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc51: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc50, lv70, alloc51)
        R.vm.kill_object(alloc50)
        R.vm.kill_object(lv70)
        alloc52: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d15(alloc51, metadata["relax.expr.Constant"][40], alloc52)
        R.vm.kill_object(alloc51)
        lv73: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][41], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc53: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc52, lv73, alloc53)
        R.vm.kill_object(alloc52)
        R.vm.kill_object(lv73)
        alloc54: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc53, alloc54)
        R.vm.kill_object(alloc53)
        alloc55: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d16(alloc54, metadata["relax.expr.Constant"][42], alloc55)
        R.vm.kill_object(alloc54)
        lv77: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][43], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc56: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc55, lv77, alloc56)
        R.vm.kill_object(alloc55)
        R.vm.kill_object(lv77)
        alloc57: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc56, alloc57)
        R.vm.kill_object(alloc56)
        alloc58: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d17(alloc57, metadata["relax.expr.Constant"][44], alloc58)
        R.vm.kill_object(alloc57)
        lv81: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][45], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc59: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc58, lv81, alloc59)
        R.vm.kill_object(alloc58)
        R.vm.kill_object(lv81)
        alloc60: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add12(alloc59, alloc49, alloc60)
        R.vm.kill_object(alloc49)
        R.vm.kill_object(alloc59)
        alloc61: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d14(alloc60, metadata["relax.expr.Constant"][46], alloc61)
        lv85: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][47], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc62: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc61, lv85, alloc62)
        R.vm.kill_object(alloc61)
        R.vm.kill_object(lv85)
        alloc63: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d15(alloc62, metadata["relax.expr.Constant"][48], alloc63)
        R.vm.kill_object(alloc62)
        lv88: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][49], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc64: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc63, lv88, alloc64)
        R.vm.kill_object(alloc63)
        R.vm.kill_object(lv88)
        alloc65: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc64, alloc65)
        R.vm.kill_object(alloc64)
        alloc66: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d18(alloc65, metadata["relax.expr.Constant"][50], alloc66)
        R.vm.kill_object(alloc65)
        lv92: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][51], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc67: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc66, lv92, alloc67)
        R.vm.kill_object(alloc66)
        R.vm.kill_object(lv92)
        alloc68: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc67, alloc68)
        R.vm.kill_object(alloc67)
        alloc69: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d17(alloc68, metadata["relax.expr.Constant"][52], alloc69)
        R.vm.kill_object(alloc68)
        lv96: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][53], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc70: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc69, lv96, alloc70)
        R.vm.kill_object(alloc69)
        R.vm.kill_object(lv96)
        alloc71: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add12(alloc70, alloc60, alloc71)
        R.vm.kill_object(alloc60)
        R.vm.kill_object(alloc70)
        alloc72: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d14(alloc71, metadata["relax.expr.Constant"][54], alloc72)
        lv100: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][55], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc73: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc72, lv100, alloc73)
        R.vm.kill_object(alloc72)
        R.vm.kill_object(lv100)
        alloc74: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d15(alloc73, metadata["relax.expr.Constant"][56], alloc74)
        R.vm.kill_object(alloc73)
        lv103: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][57], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc75: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc74, lv103, alloc75)
        R.vm.kill_object(alloc74)
        R.vm.kill_object(lv103)
        alloc76: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc75, alloc76)
        R.vm.kill_object(alloc75)
        alloc77: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d16(alloc76, metadata["relax.expr.Constant"][58], alloc77)
        R.vm.kill_object(alloc76)
        lv107: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][59], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc78: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc77, lv107, alloc78)
        R.vm.kill_object(alloc77)
        R.vm.kill_object(lv107)
        alloc79: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc78, alloc79)
        R.vm.kill_object(alloc78)
        alloc80: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d17(alloc79, metadata["relax.expr.Constant"][60], alloc80)
        R.vm.kill_object(alloc79)
        lv111: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][61], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc81: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc80, lv111, alloc81)
        R.vm.kill_object(alloc80)
        R.vm.kill_object(lv111)
        alloc82: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add12(alloc81, alloc71, alloc82)
        R.vm.kill_object(alloc71)
        R.vm.kill_object(alloc81)
        alloc83: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d14(alloc82, metadata["relax.expr.Constant"][62], alloc83)
        lv115: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][63], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc84: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc83, lv115, alloc84)
        R.vm.kill_object(alloc83)
        R.vm.kill_object(lv115)
        alloc85: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d15(alloc84, metadata["relax.expr.Constant"][64], alloc85)
        R.vm.kill_object(alloc84)
        lv118: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][65], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc86: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc85, lv118, alloc86)
        R.vm.kill_object(alloc85)
        R.vm.kill_object(lv118)
        alloc87: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc86, alloc87)
        R.vm.kill_object(alloc86)
        alloc88: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d17(alloc87, metadata["relax.expr.Constant"][66], alloc88)
        R.vm.kill_object(alloc87)
        lv122: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][67], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc89: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc88, lv122, alloc89)
        R.vm.kill_object(alloc88)
        R.vm.kill_object(lv122)
        alloc90: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add12(alloc89, alloc82, alloc90)
        R.vm.kill_object(alloc82)
        R.vm.kill_object(alloc89)
        alloc91: R.Tensor((1, 320, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 320, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d19(alloc90, metadata["relax.expr.Constant"][68], alloc91)
        lv126: R.Tensor((1, 320, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][69], R.shape([1, 320, 1, 1]), sinfo_args=(R.Tensor((1, 320, 1, 1), dtype="float32"),))
        alloc92: R.Tensor((1, 320, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 320, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add13(alloc91, lv126, alloc92)
        R.vm.kill_object(alloc91)
        R.vm.kill_object(lv126)
        alloc93: R.Tensor((1, 320, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 320, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu8(alloc92, alloc93)
        R.vm.kill_object(alloc92)
        alloc94: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d20(alloc93, metadata["relax.expr.Constant"][70], alloc94)
        R.vm.kill_object(alloc93)
        lv130: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][71], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc95: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc94, lv130, alloc95)
        R.vm.kill_object(alloc94)
        R.vm.kill_object(lv130)
        alloc96: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add12(alloc95, alloc90, alloc96)
        R.vm.kill_object(alloc90)
        R.vm.kill_object(alloc95)
        alloc97: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d14(alloc96, metadata["relax.expr.Constant"][72], alloc97)
        lv134: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][73], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc98: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc97, lv134, alloc98)
        R.vm.kill_object(alloc97)
        R.vm.kill_object(lv134)
        alloc99: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d15(alloc98, metadata["relax.expr.Constant"][74], alloc99)
        R.vm.kill_object(alloc98)
        lv137: R.Tensor((1, 640, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][75], R.shape([1, 640, 1, 1]), sinfo_args=(R.Tensor((1, 640, 1, 1), dtype="float32"),))
        alloc100: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add11(alloc99, lv137, alloc100)
        R.vm.kill_object(alloc99)
        R.vm.kill_object(lv137)
        alloc101: R.Tensor((1, 640, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 640, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu7(alloc100, alloc101)
        R.vm.kill_object(alloc100)
        alloc102: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d17(alloc101, metadata["relax.expr.Constant"][76], alloc102)
        R.vm.kill_object(alloc101)
        lv141: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][77], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc103: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc102, lv141, alloc103)
        R.vm.kill_object(alloc102)
        R.vm.kill_object(lv141)
        alloc104: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add12(alloc103, alloc96, alloc104)
        R.vm.kill_object(alloc96)
        R.vm.kill_object(alloc103)
        alloc105: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d21(alloc104, metadata["relax.expr.Constant"][78], alloc105)
        R.vm.kill_object(alloc104)
        lv145: R.Tensor((1, 160, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][79], R.shape([1, 160, 1, 1]), sinfo_args=(R.Tensor((1, 160, 1, 1), dtype="float32"),))
        alloc106: R.Tensor((1, 160, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 160, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add10(alloc105, lv145, alloc106)
        R.vm.kill_object(alloc105)
        R.vm.kill_object(lv145)
        alloc107: R.Tensor((1, 960, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 960, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d22(alloc106, metadata["relax.expr.Constant"][80], alloc107)
        R.vm.kill_object(alloc106)
        lv148: R.Tensor((1, 960, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][81], R.shape([1, 960, 1, 1]), sinfo_args=(R.Tensor((1, 960, 1, 1), dtype="float32"),))
        alloc108: R.Tensor((1, 960, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 960, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.add14(alloc107, lv148, alloc108)
        R.vm.kill_object(alloc107)
        R.vm.kill_object(lv148)
        alloc109: R.Tensor((1, 960, 14, 14), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 960, 14, 14]), R.dtype("float32"), R.prim_value(0))
        cls.relu9(alloc108, alloc109)
        R.vm.kill_object(alloc108)
        alloc110: R.Tensor((1, 960, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 960, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d23(alloc109, metadata["relax.expr.Constant"][82], alloc110)
        R.vm.kill_object(alloc109)
        lv152: R.Tensor((1, 960, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][83], R.shape([1, 960, 1, 1]), sinfo_args=(R.Tensor((1, 960, 1, 1), dtype="float32"),))
        alloc111: R.Tensor((1, 960, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 960, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add15(alloc110, lv152, alloc111)
        R.vm.kill_object(alloc110)
        R.vm.kill_object(lv152)
        alloc112: R.Tensor((1, 960, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 960, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu10(alloc111, alloc112)
        R.vm.kill_object(alloc111)
        alloc113: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d24(alloc112, metadata["relax.expr.Constant"][84], alloc113)
        R.vm.kill_object(alloc112)
        lv156: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][85], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc114: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc113, lv156, alloc114)
        R.vm.kill_object(alloc113)
        R.vm.kill_object(lv156)
        alloc115: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d25(alloc114, metadata["relax.expr.Constant"][86], alloc115)
        lv159: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][87], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc116: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc115, lv159, alloc116)
        R.vm.kill_object(alloc115)
        R.vm.kill_object(lv159)
        alloc117: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d26(alloc116, metadata["relax.expr.Constant"][88], alloc117)
        R.vm.kill_object(alloc116)
        lv162: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][89], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc118: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc117, lv162, alloc118)
        R.vm.kill_object(alloc117)
        R.vm.kill_object(lv162)
        alloc119: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc118, alloc119)
        R.vm.kill_object(alloc118)
        alloc120: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d27(alloc119, metadata["relax.expr.Constant"][90], alloc120)
        R.vm.kill_object(alloc119)
        lv166: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][91], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc121: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc120, lv166, alloc121)
        R.vm.kill_object(alloc120)
        R.vm.kill_object(lv166)
        alloc122: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc121, alloc122)
        R.vm.kill_object(alloc121)
        alloc123: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d28(alloc122, metadata["relax.expr.Constant"][92], alloc123)
        R.vm.kill_object(alloc122)
        lv170: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][93], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc124: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc123, lv170, alloc124)
        R.vm.kill_object(alloc123)
        R.vm.kill_object(lv170)
        alloc125: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add18(alloc124, alloc114, alloc125)
        R.vm.kill_object(alloc114)
        R.vm.kill_object(alloc124)
        alloc126: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d29(alloc125, metadata["relax.expr.Constant"][94], alloc126)
        lv174: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][95], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc127: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc126, lv174, alloc127)
        R.vm.kill_object(alloc126)
        R.vm.kill_object(lv174)
        alloc128: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d26(alloc127, metadata["relax.expr.Constant"][96], alloc128)
        R.vm.kill_object(alloc127)
        lv177: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][97], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc129: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc128, lv177, alloc129)
        R.vm.kill_object(alloc128)
        R.vm.kill_object(lv177)
        alloc130: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc129, alloc130)
        R.vm.kill_object(alloc129)
        alloc131: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d27(alloc130, metadata["relax.expr.Constant"][98], alloc131)
        R.vm.kill_object(alloc130)
        lv181: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][99], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc132: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc131, lv181, alloc132)
        R.vm.kill_object(alloc131)
        R.vm.kill_object(lv181)
        alloc133: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc132, alloc133)
        R.vm.kill_object(alloc132)
        alloc134: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d28(alloc133, metadata["relax.expr.Constant"][100], alloc134)
        R.vm.kill_object(alloc133)
        lv185: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][101], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc135: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc134, lv185, alloc135)
        R.vm.kill_object(alloc134)
        R.vm.kill_object(lv185)
        alloc136: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add18(alloc135, alloc125, alloc136)
        R.vm.kill_object(alloc125)
        R.vm.kill_object(alloc135)
        alloc137: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d29(alloc136, metadata["relax.expr.Constant"][102], alloc137)
        lv189: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][103], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc138: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc137, lv189, alloc138)
        R.vm.kill_object(alloc137)
        R.vm.kill_object(lv189)
        alloc139: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d26(alloc138, metadata["relax.expr.Constant"][104], alloc139)
        R.vm.kill_object(alloc138)
        lv192: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][105], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc140: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc139, lv192, alloc140)
        R.vm.kill_object(alloc139)
        R.vm.kill_object(lv192)
        alloc141: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc140, alloc141)
        R.vm.kill_object(alloc140)
        alloc142: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d27(alloc141, metadata["relax.expr.Constant"][106], alloc142)
        R.vm.kill_object(alloc141)
        lv196: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][107], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc143: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc142, lv196, alloc143)
        R.vm.kill_object(alloc142)
        R.vm.kill_object(lv196)
        alloc144: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc143, alloc144)
        R.vm.kill_object(alloc143)
        alloc145: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d28(alloc144, metadata["relax.expr.Constant"][108], alloc145)
        R.vm.kill_object(alloc144)
        lv200: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][109], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc146: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc145, lv200, alloc146)
        R.vm.kill_object(alloc145)
        R.vm.kill_object(lv200)
        alloc147: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add18(alloc146, alloc136, alloc147)
        R.vm.kill_object(alloc136)
        R.vm.kill_object(alloc146)
        alloc148: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d26(alloc147, metadata["relax.expr.Constant"][110], alloc148)
        lv204: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][111], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc149: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc148, lv204, alloc149)
        R.vm.kill_object(alloc148)
        R.vm.kill_object(lv204)
        alloc150: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc149, alloc150)
        R.vm.kill_object(alloc149)
        alloc151: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d28(alloc150, metadata["relax.expr.Constant"][112], alloc151)
        R.vm.kill_object(alloc150)
        lv208: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][113], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc152: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc151, lv208, alloc152)
        R.vm.kill_object(alloc151)
        R.vm.kill_object(lv208)
        alloc153: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add18(alloc152, alloc147, alloc153)
        R.vm.kill_object(alloc147)
        R.vm.kill_object(alloc152)
        alloc154: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d29(alloc153, metadata["relax.expr.Constant"][114], alloc154)
        lv212: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][115], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc155: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc154, lv212, alloc155)
        R.vm.kill_object(alloc154)
        R.vm.kill_object(lv212)
        alloc156: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d26(alloc155, metadata["relax.expr.Constant"][116], alloc156)
        R.vm.kill_object(alloc155)
        lv215: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][117], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc157: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc156, lv215, alloc157)
        R.vm.kill_object(alloc156)
        R.vm.kill_object(lv215)
        alloc158: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc157, alloc158)
        R.vm.kill_object(alloc157)
        alloc159: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d28(alloc158, metadata["relax.expr.Constant"][118], alloc159)
        R.vm.kill_object(alloc158)
        lv219: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][119], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc160: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc159, lv219, alloc160)
        R.vm.kill_object(alloc159)
        R.vm.kill_object(lv219)
        alloc161: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add18(alloc160, alloc153, alloc161)
        R.vm.kill_object(alloc153)
        R.vm.kill_object(alloc160)
        alloc162: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d29(alloc161, metadata["relax.expr.Constant"][120], alloc162)
        lv223: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][121], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc163: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc162, lv223, alloc163)
        R.vm.kill_object(alloc162)
        R.vm.kill_object(lv223)
        alloc164: R.Tensor((1, 512, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 512, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d30(alloc163, metadata["relax.expr.Constant"][122], alloc164)
        R.vm.kill_object(alloc163)
        lv226: R.Tensor((1, 512, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][123], R.shape([1, 512, 1, 1]), sinfo_args=(R.Tensor((1, 512, 1, 1), dtype="float32"),))
        alloc165: R.Tensor((1, 512, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 512, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add19(alloc164, lv226, alloc165)
        R.vm.kill_object(alloc164)
        R.vm.kill_object(lv226)
        alloc166: R.Tensor((1, 512, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 512, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu12(alloc165, alloc166)
        R.vm.kill_object(alloc165)
        alloc167: R.Tensor((1, 512, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 512, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d31(alloc166, metadata["relax.expr.Constant"][124], alloc167)
        R.vm.kill_object(alloc166)
        lv230: R.Tensor((1, 512, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][125], R.shape([1, 512, 1, 1]), sinfo_args=(R.Tensor((1, 512, 1, 1), dtype="float32"),))
        alloc168: R.Tensor((1, 512, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 512, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add19(alloc167, lv230, alloc168)
        R.vm.kill_object(alloc167)
        R.vm.kill_object(lv230)
        alloc169: R.Tensor((1, 512, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 512, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu12(alloc168, alloc169)
        R.vm.kill_object(alloc168)
        alloc170: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d32(alloc169, metadata["relax.expr.Constant"][126], alloc170)
        R.vm.kill_object(alloc169)
        lv234: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][127], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc171: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc170, lv234, alloc171)
        R.vm.kill_object(alloc170)
        R.vm.kill_object(lv234)
        alloc172: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add18(alloc171, alloc161, alloc172)
        R.vm.kill_object(alloc161)
        R.vm.kill_object(alloc171)
        alloc173: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d25(alloc172, metadata["relax.expr.Constant"][128], alloc173)
        lv238: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][129], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc174: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc173, lv238, alloc174)
        R.vm.kill_object(alloc173)
        R.vm.kill_object(lv238)
        alloc175: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d26(alloc174, metadata["relax.expr.Constant"][130], alloc175)
        R.vm.kill_object(alloc174)
        lv241: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][131], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc176: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc175, lv241, alloc176)
        R.vm.kill_object(alloc175)
        R.vm.kill_object(lv241)
        alloc177: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc176, alloc177)
        R.vm.kill_object(alloc176)
        alloc178: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d27(alloc177, metadata["relax.expr.Constant"][132], alloc178)
        R.vm.kill_object(alloc177)
        lv245: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][133], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc179: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc178, lv245, alloc179)
        R.vm.kill_object(alloc178)
        R.vm.kill_object(lv245)
        alloc180: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc179, alloc180)
        R.vm.kill_object(alloc179)
        alloc181: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d28(alloc180, metadata["relax.expr.Constant"][134], alloc181)
        R.vm.kill_object(alloc180)
        lv249: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][135], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc182: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc181, lv249, alloc182)
        R.vm.kill_object(alloc181)
        R.vm.kill_object(lv249)
        alloc183: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add18(alloc182, alloc172, alloc183)
        R.vm.kill_object(alloc172)
        R.vm.kill_object(alloc182)
        alloc184: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d26(alloc183, metadata["relax.expr.Constant"][136], alloc184)
        lv253: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][137], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc185: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc184, lv253, alloc185)
        R.vm.kill_object(alloc184)
        R.vm.kill_object(lv253)
        alloc186: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc185, alloc186)
        R.vm.kill_object(alloc185)
        alloc187: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d28(alloc186, metadata["relax.expr.Constant"][138], alloc187)
        R.vm.kill_object(alloc186)
        lv257: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][139], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc188: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc187, lv257, alloc188)
        R.vm.kill_object(alloc187)
        R.vm.kill_object(lv257)
        alloc189: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add18(alloc188, alloc183, alloc189)
        R.vm.kill_object(alloc183)
        R.vm.kill_object(alloc188)
        alloc190: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d26(alloc189, metadata["relax.expr.Constant"][140], alloc190)
        lv261: R.Tensor((1, 1024, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][141], R.shape([1, 1024, 1, 1]), sinfo_args=(R.Tensor((1, 1024, 1, 1), dtype="float32"),))
        alloc191: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add17(alloc190, lv261, alloc191)
        R.vm.kill_object(alloc190)
        R.vm.kill_object(lv261)
        alloc192: R.Tensor((1, 1024, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 1024, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu11(alloc191, alloc192)
        R.vm.kill_object(alloc191)
        alloc193: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d28(alloc192, metadata["relax.expr.Constant"][142], alloc193)
        R.vm.kill_object(alloc192)
        lv265: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][143], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc194: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc193, lv265, alloc194)
        R.vm.kill_object(alloc193)
        R.vm.kill_object(lv265)
        alloc195: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage4, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        R.vm.kill_object(storage4)
        cls.add18(alloc194, alloc189, alloc195)
        R.vm.kill_object(alloc189)
        R.vm.kill_object(alloc194)
        alloc196: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d25(alloc195, metadata["relax.expr.Constant"][144], alloc196)
        lv269: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][145], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc197: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add16(alloc196, lv269, alloc197)
        R.vm.kill_object(alloc196)
        R.vm.kill_object(lv269)
        alloc198: R.Tensor((1, 512, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 512, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d30(alloc197, metadata["relax.expr.Constant"][146], alloc198)
        R.vm.kill_object(alloc197)
        lv272: R.Tensor((1, 512, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][147], R.shape([1, 512, 1, 1]), sinfo_args=(R.Tensor((1, 512, 1, 1), dtype="float32"),))
        alloc199: R.Tensor((1, 512, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 512, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add19(alloc198, lv272, alloc199)
        R.vm.kill_object(alloc198)
        R.vm.kill_object(lv272)
        alloc200: R.Tensor((1, 512, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 512, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu12(alloc199, alloc200)
        R.vm.kill_object(alloc199)
        alloc201: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d32(alloc200, metadata["relax.expr.Constant"][148], alloc201)
        R.vm.kill_object(alloc200)
        lv276: R.Tensor((1, 256, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][149], R.shape([1, 256, 1, 1]), sinfo_args=(R.Tensor((1, 256, 1, 1), dtype="float32"),))
        alloc202: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage3, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        R.vm.kill_object(storage3)
        cls.add16(alloc201, lv276, alloc202)
        R.vm.kill_object(alloc201)
        R.vm.kill_object(lv276)
        alloc203: R.Tensor((1, 256, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 256, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.add18(alloc202, alloc195, alloc203)
        R.vm.kill_object(alloc195)
        R.vm.kill_object(alloc202)
        alloc204: R.Tensor((1, 960, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage1, R.prim_value(0), R.shape([1, 960, 7, 7]), R.dtype("float32"), R.prim_value(0))
        R.vm.kill_object(storage1)
        cls.conv2d33(alloc203, metadata["relax.expr.Constant"][150], alloc204)
        R.vm.kill_object(alloc203)
        lv280: R.Tensor((1, 960, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][151], R.shape([1, 960, 1, 1]), sinfo_args=(R.Tensor((1, 960, 1, 1), dtype="float32"),))
        alloc205: R.Tensor((1, 960, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage2, R.prim_value(0), R.shape([1, 960, 7, 7]), R.dtype("float32"), R.prim_value(0))
        R.vm.kill_object(storage2)
        cls.add15(alloc204, lv280, alloc205)
        R.vm.kill_object(alloc204)
        R.vm.kill_object(lv280)
        alloc206: R.Tensor((1, 960, 7, 7), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1, 960, 7, 7]), R.dtype("float32"), R.prim_value(0))
        cls.relu10(alloc205, alloc206)
        R.vm.kill_object(alloc205)
        storage5: R.Object = R.vm.alloc_storage(R.shape([5120]), R.prim_value(0), R.dtype("uint8"), R.str("global"))
        alloc207: R.Tensor((1, 960, 1, 1), dtype="float32") = R.vm.alloc_tensor(storage5, R.prim_value(0), R.shape([1, 960, 1, 1]), R.dtype("float32"), R.prim_value(0))
        cls.mean(alloc206, alloc207)
        R.vm.kill_object(alloc206)
        storage6: R.Object = R.vm.alloc_storage(R.shape([5120]), R.prim_value(0), R.dtype("uint8"), R.str("global"))
        alloc208: R.Tensor((1, 1280, 1, 1), dtype="float32") = R.vm.alloc_tensor(storage6, R.prim_value(0), R.shape([1, 1280, 1, 1]), R.dtype("float32"), R.prim_value(0))
        cls.conv2d34(alloc207, metadata["relax.expr.Constant"][152], alloc208)
        R.vm.kill_object(alloc207)
        lv285: R.Tensor((1, 1280, 1, 1), dtype="float32") = R.call_packed("vm.builtin.reshape", metadata["relax.expr.Constant"][153], R.shape([1, 1280, 1, 1]), sinfo_args=(R.Tensor((1, 1280, 1, 1), dtype="float32"),))
        alloc209: R.Tensor((1, 1280, 1, 1), dtype="float32") = R.vm.alloc_tensor(storage5, R.prim_value(0), R.shape([1, 1280, 1, 1]), R.dtype("float32"), R.prim_value(0))
        cls.add20(alloc208, lv285, alloc209)
        R.vm.kill_object(alloc208)
        R.vm.kill_object(lv285)
        alloc210: R.Tensor((1, 1280, 1, 1), dtype="float32") = R.vm.alloc_tensor(storage6, R.prim_value(0), R.shape([1, 1280, 1, 1]), R.dtype("float32"), R.prim_value(0))
        R.vm.kill_object(storage6)
        cls.relu13(alloc209, alloc210)
        R.vm.kill_object(alloc209)
        lv288: R.Tensor((1, 1280), dtype="float32") = R.call_packed("vm.builtin.reshape", alloc210, R.shape([1, 1280]), sinfo_args=(R.Tensor((1, 1280), dtype="float32"),))
        R.vm.kill_object(alloc210)
        alloc211: R.Tensor((1280, 1000), dtype="float32") = R.vm.alloc_tensor(storage, R.prim_value(0), R.shape([1280, 1000]), R.dtype("float32"), R.prim_value(0))
        R.vm.kill_object(storage)
        cls.transpose(metadata["relax.expr.Constant"][154], alloc211)
        alloc212: R.Tensor((1, 1000), dtype="float32") = R.vm.alloc_tensor(storage5, R.prim_value(0), R.shape([1, 1000]), R.dtype("float32"), R.prim_value(0))
        R.vm.kill_object(storage5)
        cls.matmul(lv288, alloc211, alloc212)
        R.vm.kill_object(lv288)
        R.vm.kill_object(alloc211)
        storage_1: R.Object = R.vm.alloc_storage(R.shape([4000]), R.prim_value(0), R.dtype("uint8"), R.str("global"))
        alloc213: R.Tensor((1, 1000), dtype="float32") = R.vm.alloc_tensor(storage_1, R.prim_value(0), R.shape([1, 1000]), R.dtype("float32"), R.prim_value(0))
        R.vm.kill_object(storage_1)
        cls.add21(alloc212, metadata["relax.expr.Constant"][155], alloc213)
        R.vm.kill_object(alloc212)
        return alloc213

# Metadata omitted. Use show_meta=True in script() method to show it.