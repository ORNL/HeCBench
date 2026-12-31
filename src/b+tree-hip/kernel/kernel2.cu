//  findRangeK function

__global__ void 
findRangeK(const long height,
           const knode *__restrict__ knodesD,
           const long knodes_elem,
           long *currKnodeD,
           long *offsetD,
           long *lastKnodeD,
           long *offset_2D,
           const int *__restrict__ startD,
           const int *__restrict__ endD,
           int *RecstartD,
           int *__restrict__ ReclenD)
{

  // private thread IDs
  int thid = threadIdx.x;
  int bid = blockIdx.x;

  for(int i = 0; i < height; i++){

    if((knodesD[currKnodeD[bid]].keys[thid] <= startD[bid]) && (knodesD[currKnodeD[bid]].keys[thid+1] > startD[bid])){
      // this conditional statement is inserted to avoid crush due to but in original code
      // "offset[bid]" calculated below that later addresses part of knodes goes outside of its bounds cause segmentation fault
      // more specifically, values saved into knodes->indices in the main function are out of bounds of knodes that they address
      if(knodesD[currKnodeD[bid]].indices[thid] < knodes_elem){
        offsetD[bid] = knodesD[currKnodeD[bid]].indices[thid];
      }
    }
    if((knodesD[lastKnodeD[bid]].keys[thid] <= endD[bid]) && (knodesD[lastKnodeD[bid]].keys[thid+1] > endD[bid])){
      // this conditional statement is inserted to avoid crush due to but in original code
      // "offset_2[bid]" calculated below that later addresses part of knodes goes outside of its bounds cause segmentation fault
      // more specifically, values saved into knodes->indices in the main function are out of bounds of knodes that they address
      if(knodesD[lastKnodeD[bid]].indices[thid] < knodes_elem){
        offset_2D[bid] = knodesD[lastKnodeD[bid]].indices[thid];
      }
    }
    __syncthreads();

    // set for next tree level
    if(thid==0){
      currKnodeD[bid] = offsetD[bid];
      lastKnodeD[bid] = offset_2D[bid];
    }
    __syncthreads();
  }

  // Find the index of the starting record
  if(knodesD[currKnodeD[bid]].keys[thid] == startD[bid]){
    RecstartD[bid] = knodesD[currKnodeD[bid]].indices[thid];
  }
  __syncthreads();

  // Find the index of the ending record
  if(knodesD[lastKnodeD[bid]].keys[thid] == endD[bid]){
    ReclenD[bid] = knodesD[lastKnodeD[bid]].indices[thid] - RecstartD[bid]+1;
  }
}
