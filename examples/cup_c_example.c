#include "cupricer/cup.h"
#include <stdio.h>

int main(void) {
    cup_context_config_v1 context_cfg={
        sizeof(context_cfg),CUP_ABI_VERSION,CUP_CPU,2,0,0
    };
    cup_mc_config_v1 mc={
        sizeof(mc),CUP_ABI_VERSION,131072,12345,1,0
    };
    cup_european_v1 option={
        sizeof(option),CUP_ABI_VERSION,100,100,.95,.2,1,CUP_CALL,0
    };
    cup_result_v1 result;
    cup_error error;
    cup_context* context=NULL;

    int32_t status=cup_context_create_v1(&context_cfg,&context,&error);
    if (status!=CUP_OK) {
        fprintf(stderr,"%s\n",error.message);
        return 1;
    }

    status=cup_price_european_v1(
        context,&option,1,&mc,&result,1,sizeof(result),&error
    );

    if (status==CUP_OK) {
        printf(
            "price=%.8f se=%.8f observations=%llu backend=%u fallback=%d\n",
            result.price,result.standard_error,
            (unsigned long long)result.observations,
            result.actual_backend,result.fallback_status
        );
    } else {
        fprintf(stderr,"%s\n",error.message);
    }

    const int32_t cleanup=cup_context_destroy(context);
    return status==CUP_OK&&cleanup==CUP_OK?0:1;
}
